"""測試端 DINO 自我訓練（Fable 11/25 晚）＋和 dsup 的共識層名單。
- 特徵：results/dsup_test.npz（DINOv2-small CLS＋patch 平均，減同張中位數），測試端自己標準化。
- 正例 = v22 原有偽彩色熱點（core）；負例 = v25 名次 > 982 的模組（rest）；其他不標。依影像隨機分 2 折，折外打分、各折內轉名次。
- 共識層 = v25 沒選、relarea > 0.3，且 dsup 和 DINO-ST 都在 v25 沒選模組中的前 600 名 → 依兩者名次平均排序。
  python tools/dino_st.py   → results/dst_test.csv、results/p_cons.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import sys
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from dino_sup import rel  # noqa: E402

te = np.load(PROJ / "results" / "dsup_test.npz")
T = StandardScaler().fit_transform(rel(te["E"], te["img"]))
d = pd.DataFrame({"key": te["key"], "idx": te["idx"]}).merge(pd.read_csv(PROJ / "results" / "v25_pc_rank.csv"), on=["key", "idx"], how="left")
st = np.where(d.v22_hot, "core", np.where(d.v25_hot, "ext", np.where(d["rank"] <= 982, "tail", "rest")))
lab = np.where(st == "core", 1, np.where(st == "rest", 0, -1))
uk = np.unique(d.key); rng = np.random.default_rng(0); rng.shuffle(uk)
fold = np.isin(d.key, uk[: len(uk) // 2]).astype(int)
s = np.zeros(len(T))
for f in (0, 1):
    m = (fold != f) & (lab >= 0)
    oof = LogisticRegression(C=0.001, max_iter=3000, class_weight="balanced").fit(T[m], lab[m]).decision_function(T[fold == f])
    s[fold == f] = pd.Series(oof).rank(pct=True).values
d["dst"] = s
d = d.merge(pd.read_csv(PROJ / "results" / "dsup_test.csv"), on=["key", "idx"])
d = d.merge(pd.read_csv(PROJ / "results" / "pc_feats_all.csv")[["key", "idx", "relarea"]], on=["key", "idx"])
cr = np.isin(st, ["core", "rest"])
print("DINO-ST 折外 core vs rest AUROC %.3f；Spearman 和 dsup %.3f" % (roc_auc_score(st[cr] == "core", s[cr]), d.dst.corr(d.p, method="spearman")))
d[["key", "idx", "dst"]].to_csv(PROJ / "results" / "dst_test.csv", index=False)
U = d[~d.v25_hot & (d.relarea > 0.3)].copy()
U["r1"] = U.p.rank(ascending=False); U["r2"] = U.dst.rank(ascending=False)
C = U[(U.r1 <= 600) & (U.r2 <= 600)].assign(avg=lambda x: x.r1 + x.r2).sort_values("avg")
C[["key", "idx"]].to_csv(PROJ / "results" / "p_cons.csv", index=False)
A0 = set(map(tuple, pd.read_csv(PROJ / "results" / "p_dsup300.csv")[["key", "idx"]].values))
print(f"共識層 {len(C)} 片、{C.key.nunique()} 張；和 v53 A 重疊 {len(A0 & set(zip(C.key, C.idx)))}；st 組成 {pd.Series(st[C.index]).value_counts().to_dict() if False else ''}")
print("共識層 v25 名次分布", C['rank'].describe()[['min', '50%', 'max']].astype(int).to_dict())
