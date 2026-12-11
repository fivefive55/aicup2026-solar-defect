"""11/26 Fable 建議的「已知比例袋子」融合排序：用 Public 量過的分層命中率當弱監督，擬合 ≤6 個權重。
（用 Public 分數當弱監督，參數少，報告要揭露。）
特徵（都先轉成測試偽彩色模組內百分位，再轉 logit）：dsup p、dst（舊測試端 DINO 自訓）、v25 s2、thB（藍通道 top-hat）、
DINO 同張異常 dtop5、亮度名次 mean_pct。
模型：logit q = b + Σ w·z；損失 = Σ_袋 n·(平均 q − 量到的比例)² /(r(1−r)) ＋ λ‖w‖²。
輸出：results/bag_test.csv（key, idx, q）、results/p_bag300.csv（v25 未選、dsup 600 外、relarea>0.3 的前 300）。
  python tools/bag_fuse.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PROJ = Path(__file__).resolve().parent.parent
R = PROJ / "results"
d = pd.read_csv(R / "v25_pc_rank.csv")[["key", "idx", "v22_hot", "v25_hot", "rank"]]
d = d.merge(pd.read_csv(R / "dsup_test.csv"), on=["key", "idx"])
d = d.merge(pd.read_csv(R / "dst_test.csv"), on=["key", "idx"])
d = d.merge(pd.read_csv(R / "pc_feats_all.csv")[["key", "idx", "s2", "relarea"]], on=["key", "idx"])
d = d.merge(pd.read_csv(R / "pc_rgb_feats.csv")[["key", "idx", "thB", "mean_pct"]], on=["key", "idx"], how="left")
d = d.merge(pd.read_csv(R / "dino_test.csv")[["key", "idx", "dtop5"]], on=["key", "idx"], how="left")
FE = ["p", "dst", "s2", "thB", "dtop5", "mean_pct"]
Z = np.column_stack([d[c].fillna(d[c].median()).rank(pct=True).clip(0.0005, 0.9995) for c in FE])
Z = np.log(Z / (1 - Z))


def added_hot(sub):
    v = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
    s_ = json.loads((PROJ / "submissions" / sub).read_text(encoding="utf-8"))
    out = set()
    for k, objs in s_.items():
        pos_ = {json.dumps(o["points"]): i for i, o in enumerate(v[k])}
        for o in objs:
            if o["label"] == "hotspot":
                i = pos_.get(json.dumps(o["points"]))
                if i is not None and v[k][i]["label"] == "solar_panel":
                    out.add((k, i))
    return out


S = lambda f: set(map(tuple, pd.read_csv(R / f)[["key", "idx"]].values))
keyset = list(zip(d.key, d.idx))
mask = lambda L: np.array([t in L for t in keyset])
core = d.v22_hot.astype(bool).values; v25 = d.v25_hot.astype(bool).values
bags = [  # 名稱, 遮罩, 比例, 權重倍數
    ("core", core, 0.80, 0.5), ("v25新增", v25 & ~core, 0.56, 0.5),
    ("dsupA", mask(S("p_dsup300.csv")), 0.535, 1), ("dsupB", mask(S("p_dsup600.csv")), 0.31, 0.7),
    ("thB", mask(S("p_thB300.csv")), 0.31, 1), ("dino", mask(S("p_dino300.csv")), 0.38, 0.4),
    ("psat", mask(added_hot("solar_v44_psat3ch.json")), 0.087, 1), ("sband", mask(added_hot("solar_v45_sband3ch.json")), 0.087, 1),
    ("rankadd", mask(added_hot("solar_v34_rankadd.json") - set(zip(d.key[v25], d.idx[v25]))), 0.15, 1),
    ("ST100", mask(added_hot("solar_v46_oofst3ch.json")), 0.255, 1),
]
known = np.zeros(len(d), bool)
for _, m, _, _ in bags:
    known |= m
bags.append(("其餘", ~v25 & ~known, 0.03, 0.3))
for n, m, r, _ in bags:
    print(f"袋 {n}: {m.sum()} 片，比例 {r}")


def q_of(th):
    return 1 / (1 + np.exp(-(th[0] + Z @ th[1:])))


def loss(th, lam=0.5):
    q = q_of(th); L = 0.0
    for _, m, r, w in bags:
        L += w * m.sum() * (q[m].mean() - r) ** 2 / (r * (1 - r))
    return L / 1000 + lam * np.sum(th[1:] ** 2) / 1000


th = minimize(loss, np.r_[-3.0, np.zeros(len(FE))], method="L-BFGS-B").x
q = q_of(th)
print("權重：b %.2f " % th[0] + "  ".join(f"{c} {w:+.2f}" for c, w in zip(FE, th[1:])))
for n, m, r, _ in bags:
    print(f"  {n}: 量到 {r:.3f} → 擬合 {q[m].mean():.3f}")
# 留一袋檢驗：每次拿掉一個測試層袋，看擬合預測它多準
print("留一袋：")
for j, (n, m, r, w) in enumerate(bags):
    if n in ("core", "v25新增", "其餘"):
        continue
    saved = bags[j]; bags[j] = (n, m, r, 0.0)
    t2 = minimize(loss, th, method="L-BFGS-B").x
    bags[j] = saved
    print(f"  {n}: 量到 {r:.3f}，沒看到它時預測 {q_of(t2)[m].mean():.3f}")
d["q"] = q
d600 = mask(S("p_dsupL_1_600.csv"))
cand = d[~v25 & ~d600 & (d.relarea > 0.3).values].sort_values("q", ascending=False)
print(f"dsup 600 外、v25 未選：預測 ≥0.35 有 {(cand.q >= 0.35).sum()} 片、≥0.30 有 {(cand.q >= 0.30).sum()}、≥0.268 有 {(cand.q >= 0.268).sum()}")
top = cand.head(300)
print(f"前 300 預測平均 {top.q.mean():.3f}（第 300 名 {top.q.iloc[-1]:.3f}）；{top.key.nunique()} 張；∩fuse269 {len(set(zip(top.key, top.idx)) & S('p_fuse269.csv'))}")
top[["key", "idx"]].to_csv(R / "p_bag300.csv", index=False)
d[["key", "idx", "q"]].to_csv(R / "bag_test.csv", index=False)
fz = S("p_fuse269.csv"); m = mask(fz)
print(f"fuse269 預測平均 {q[m].mean():.3f}")
