"""11/26：dsup 在 Public 量到前 300 命中 0.53、301–600 約 0.31 之後，做測試端自我訓練（v22 那一招）。
- 特徵：DINOv2-small（results/dsup_test.npz，減同張中位數）；可選再接 dsup 分數本身。
- 正例種子 = v22 core ∪ dsup 前 300（v25 沒選的；Public 命中約 0.53）；負例 = v25 名次 > 982 且 dsup 名次 > NEG 的模組。
- 依影像隨機分 2 折，折外打分、各折內轉名次；另外訓練時混入訓練集（有監督）特徵，權重 W。
- 輸出 results/dst2_test.csv（key, idx, s_st, s_mix）與各名單和已量層的重疊。
  python tools/dino_st2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from dino_sup import rel  # noqa: E402

NEG = 3000
R = PROJ / "results"
te = np.load(R / "dsup_test.npz")
tr = np.load(R / "dsup_train.npz")
Xtr, ytr = rel(tr["E"], tr["img"]), tr["y"].astype(int)
Xte = rel(te["E"], te["img"])
sc = StandardScaler().fit(np.vstack([Xtr, Xte]))
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

d = pd.DataFrame({"key": te["key"], "idx": te["idx"]}).merge(pd.read_csv(R / "v25_pc_rank.csv"), on=["key", "idx"], how="left")
d = d.merge(pd.read_csv(R / "dsup_test.csv"), on=["key", "idx"], how="left")
d["dr"] = np.inf
u = ~d.v25_hot.astype(bool)
d.loc[u, "dr"] = d.loc[u, "p"].rank(ascending=False)
pos = d.v22_hot.astype(bool) | (d.dr <= 300)
neg = (d["rank"] > 982) & (d.dr > NEG)
lab = np.where(pos, 1, np.where(neg, 0, -1))
print(f"種子：正 {pos.sum()}（core {int(d.v22_hot.sum())}＋dsup300）負 {neg.sum()}")

uk = np.unique(d.key); rng = np.random.default_rng(0); rng.shuffle(uk)
fold = np.isin(d.key, uk[: len(uk) // 2]).astype(int)
out = {}
for name, W in [("s_st", 0.0), ("s_mix", 1.0)]:
    s = np.zeros(len(d))
    for f in (0, 1):
        m = (fold != f) & (lab >= 0)
        X = Xte[m]; y = lab[m]; w = np.ones(len(y))
        if W > 0:
            X = np.vstack([X, Xtr]); y = np.concatenate([y, ytr])
            # 訓練集整體權重 = 測試種子總權重 × W
            w = np.concatenate([w, np.full(len(ytr), W * m.sum() / len(ytr))])
        lr = LogisticRegression(C=0.001, max_iter=4000, class_weight="balanced").fit(X, y, sample_weight=w)
        s[fold == f] = pd.Series(lr.decision_function(Xte[fold == f])).rank(pct=True).values
    out[name] = s
    d[name] = s

S = lambda f: set(map(tuple, pd.read_csv(R / f)[["key", "idx"]].values))
layers = {"dsupA(0.53)": S("p_dsup300.csv"), "dsupB(0.31)": S("p_dsup600.csv"), "thB(0.31)": S("p_thB300.csv"), "dino(B?)": S("p_dino300.csv")}
U = d[u].copy()
for c in ("p", "s_st", "s_mix"):
    U["r_" + c] = U[c].rank(ascending=False)
for c in ("p", "s_st", "s_mix"):
    top = U.nsmallest(600, "r_" + c); t3 = set(zip(top.key[:300], top.idx[:300])); t6 = set(zip(top.key, top.idx))
    print(f"{c}: 前300∩" + "、".join(f"{n} {len(t3 & L)}" for n, L in layers.items()) + " | 前600∩" + "、".join(f"{n} {len(t6 & L)}" for n, L in layers.items()))
# 已量層在各排序中的平均百分位（越小越前面）
for n, L in layers.items():
    m = [(k, i) in L for k, i in zip(U.key, U.idx)]
    print(n, {c: round(float(U.loc[m, "r_" + c].median()), 0) for c in ("p", "s_st", "s_mix")})
d[["key", "idx", "s_st", "s_mix"]].to_csv(R / "dst2_test.csv", index=False)
print("→ results/dst2_test.csv")
