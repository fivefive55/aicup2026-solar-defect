"""11/26 Fable 第 3 傳候選：測試端兩視角自訓（老師 dsup／DINO，學生＝手工特徵）。
- 老師種子：正 = v22 core ∪ dsup 未選前 150；負 = dsup 名次 > 3000 且 v25 名次 > 1300。
- 學生特徵：pc_feats_all.csv（去掉 rank、s2、v22_hot、v25_hot）＋ pc_rgb_feats.csv 的 mL、conB、conL、mean_pct（不含 thB，閘門要用）。
- 依影像隨機 2 折交叉擬合（HistGradientBoosting），各折內轉名次；最終 = dsup 名次和學生名次平均。
- 閘門：學生分數下，(thB300 − dsup600) 的平均百分位要明顯高於 psat330、sband300（Public 量到 0.31 vs 0.085）。
- 輸出 results/cot_test.csv、results/p_cot300.csv（v25 未選、dsup 600 外、relarea>0.3，依最終分數前 300）。
  python tools/cotrain.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

PROJ = Path(__file__).resolve().parent.parent
R = PROJ / "results"
F = pd.read_csv(R / "pc_feats_all.csv")
G = pd.read_csv(R / "pc_rgb_feats.csv")[["key", "idx", "mL", "conB", "conL", "mean_pct"]]
d = F.merge(G, on=["key", "idx"], how="left").merge(pd.read_csv(R / "dsup_test.csv"), on=["key", "idx"])
import os
DROP = os.environ.get("COT_DROP", "").split(",") if os.environ.get("COT_DROP") else []
feat = [c for c in F.columns if c not in ("key", "idx", "rank", "s2", "v22_hot", "v25_hot") and c not in DROP] + [c for c in ["mL", "conB", "conL", "mean_pct"] if c not in DROP]
v25 = d.v25_hot.astype(bool)
d["dr"] = np.inf
d.loc[~v25, "dr"] = d.loc[~v25, "p"].rank(ascending=False)
pos = d.v22_hot.astype(bool) | (d.dr <= 150)
neg = (d.dr > 3000) & (d["rank"] > 1300)
lab = np.where(pos, 1, np.where(neg, 0, -1))
print(f"特徵 {len(feat)}；種子 正 {pos.sum()} 負 {neg.sum()}")

uk = np.unique(d.key); rng = np.random.default_rng(0); rng.shuffle(uk)
fold = np.isin(d.key, uk[: len(uk) // 2]).astype(int)
X = d[feat].to_numpy(float)
s = np.zeros(len(d))
for f in (0, 1):
    m = (fold != f) & (lab >= 0)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                         class_weight="balanced", random_state=0).fit(X[m], lab[m])
    s[fold == f] = pd.Series(clf.predict_proba(X[fold == f])[:, 1]).rank(pct=True).values
d["stu"] = s


# 閘門：從提交檔還原 psat330（v44 A）、sband300（v45 A）名單（用框座標對回 v25 idx）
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
d600 = S("p_dsupL_1_600.csv")
L = {"thB−dsup600(0.31)": S("p_thB300.csv") - d600, "psat330(0.09)": added_hot("solar_v44_psat3ch.json"),
     "sband300(0.09)": added_hot("solar_v45_sband3ch.json"), "dsupA(0.53)": S("p_dsup300.csv"), "dsupB(0.31)": S("p_dsup600.csv")}
U = d[~v25].copy()
U["stu_pct"] = U.stu.rank(pct=True)
for n, Ls in L.items():
    m = np.array([(k, i) in Ls for k, i in zip(U.key, U.idx)])
    print(f"閘門 {n}: {m.sum()} 片，學生百分位平均 {U.stu_pct[m].mean():.3f}")

d["fin"] = -(d.dr.rank() + pd.Series(-d.stu).rank()) / 2  # 越大越前（只對未選有意義）
d.loc[v25, "fin"] = -np.inf
d = d.merge(pd.read_csv(R / "pc_feats_all.csv")[["key", "idx"]], on=["key", "idx"])
cand = d[~v25 & (d.relarea > 0.3) & ~pd.Series([(k, i) in d600 for k, i in zip(d.key, d.idx)], index=d.index)]
top = cand.sort_values("fin", ascending=False).head(300)
top[["key", "idx"]].to_csv(R / "p_cot300.csv", index=False)
d[["key", "idx", "stu", "fin"]].to_csv(R / "cot_test.csv", index=False)
print(f"p_cot300：300 片、{top.key.nunique()} 張；dsup 名次中位 {top.dr.median():.0f}；學生百分位中位 {top.stu.median():.3f}")
for n in ("thB", "dino", "dst", "wide", "plres"):
    print(f"  ∩{n}300 {len(set(zip(top.key, top.idx)) & S(f'p_{n}300.csv'))}", end="")
print("  ∩fuse269", len(set(zip(top.key, top.idx)) & S("p_fuse269.csv")))

