"""EO 每片模組判斷是不是 crack：5 折整組留出、門檻掃描、每組召回率。存 models/crack_lr_*.pkl。

  python tools/eo_module_features.py && python tools/crack_classifier.py    # → reports/exp_E10_crack.md
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from eo_module_features import EO_FEATS  # noqa: E402

POS = ("G01", "G04", "G07")


def make():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000))


def oof(df, cols):
    p = np.zeros(len(df))
    for k in sorted(df.fold.unique()):
        tr, te = df.fold != k, df.fold == k
        p[te.values] = make().fit(df.loc[tr, cols].values, df.loc[tr, "y"].values).predict_proba(df.loc[te, cols].values)[:, 1]
    return p


def prf(y, pred):
    tp = int((pred & (y == 1)).sum())
    P, R = tp / max(pred.sum(), 1), tp / max((y == 1).sum(), 1)
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def main():
    df = pd.read_csv(PROJ / "reports" / "eo_module_features.csv", dtype={"fold": str})
    p = oof(df, EO_FEATS)
    L = ["# E10 EO crack 分類器（每片模組；5 折整組留出；位置用 GT 框）", "",
         f"模組 {len(df)} 片，crack {int(df.y.sum())} 片（G01 34、G04 310、G07 8）。", "",
         "每折 AP：" + "、".join(f"折{k} {average_precision_score(df.y[(df.fold == k).values], p[(df.fold == k).values]):.3f}"
                              for k in sorted(df.fold.unique()) if df.y[(df.fold == k).values].sum()) +
         f"；合併 {average_precision_score(df.y, p):.3f}", "",
         "| 門檻 | precision | recall | F1 | 判成 crack | " + " | ".join(f"{g} 召回" for g in POS) + " |", "|---" * (5 + len(POS)) + "|"]
    for thr in (0.3, 0.5, 0.7, 0.9, 0.95, 0.98):
        P, R, F = prf(df.y.values, p > thr)
        rec = [f"{(p[(df.group == g).values & (df.y == 1).values] > thr).mean():.2f}" for g in POS]
        L.append(f"| {thr} | {P:.3f} | {R:.3f} | **{F:.3f}** | {(p > thr).sum()} | " + " | ".join(rec) + " |")
    print("\n".join(L))
    (PROJ / "reports" / "exp_E10_crack.md").write_text("\n".join(L), encoding="utf-8")
    (PROJ / "models").mkdir(exist_ok=True)
    pickle.dump(make().fit(df[EO_FEATS].values, df.y.values), open(PROJ / "models" / "crack_lr_all.pkl", "wb"))
    for k in sorted(df.fold.unique()):
        tr = df[df.fold != k]
        pickle.dump(make().fit(tr[EO_FEATS].values, tr.y.values), open(PROJ / "models" / f"crack_lr_not{k}.pkl", "wb"))


if __name__ == "__main__":
    main()
