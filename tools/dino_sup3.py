"""11/26 Fable 第 2 點：dsup 的領域隨機化（多種上色版本併進同一個 LR），只用已算好的嵌入快取：
- dsup_train.npz（手寫 ironbow 拉滿）、dsup_train_j85.npz（同上＋JPEG 85）、dsup2_train.npz（經驗色表＋分位數對應＋縮放，2 版）。
各版本各自減同張中位數後疊在一起訓練；折外評估只看原版那一份（避免重複計）。
測試特徵同 dsup（results/dsup_test.npz）。輸出 results/dsup3_test.csv（key, idx, p3）。
  python tools/dino_sup3.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from dino_sup import rel  # noqa: E402

R = PROJ / "results"
parts = []
a = np.load(R / "dsup_train.npz"); parts.append(("orig", rel(a["E"], a["img"]), a["y"].astype(int), a["fold"], a["img"]))
b = np.load(R / "dsup_train_j85.npz"); parts.append(("j85", rel(b["E"], b["img"]), b["y"].astype(int), b["fold"], b["img"] + 100000))
c = np.load(R / "dsup2_train.npz"); parts.append(("emp", rel(c["E"], c["img"]), c["y"].astype(int), c["fold"], c["img"] + 200000))
X = np.vstack([p[1] for p in parts]); y = np.concatenate([p[2] for p in parts]); fold = np.concatenate([p[3] for p in parts])
src = np.concatenate([[p[0]] * len(p[2]) for p in parts])
print({p[0]: len(p[2]) for p in parts})
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=4000, class_weight="balanced"))
ev = src == "orig"
for name, use in [("只用原版", src == "orig"), ("原版＋j85＋經驗色表", np.ones(len(y), bool))]:
    oof = np.full(len(y), np.nan)
    for f in np.unique(fold):
        m = fold == f
        oof[m & ev] = mk().fit(X[use & ~m], y[use & ~m]).decision_function(X[m & ev])
    print(f"{name}: 折外（原版）AUROC {roc_auc_score(y[ev], oof[ev]):.3f}  AP {average_precision_score(y[ev], oof[ev]):.3f}")
te = np.load(R / "dsup_test.npz")
p3 = mk().fit(X, y).decision_function(rel(te["E"], te["img"]))
pd.DataFrame({"key": te["key"], "idx": te["idx"], "p3": p3}).to_csv(R / "dsup3_test.csv", index=False)
print("→ results/dsup3_test.csv")
