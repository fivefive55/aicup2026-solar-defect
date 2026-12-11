"""E20 自我訓練（本機驗證）：把模擬的偽彩色影像當成「沒有標籤的測試集」，用第一輪分類器挑種子，再在這批影像上重新訓練。

  python tools/self_train.py       # → reports/exp_E20_selftrain.md

- 模擬「測試集」：訓練 IR × 留出色表（hot、ironbow）× 溫度上限 Q（85、90）；標籤只拿來評分。
- 第一輪：FEATS＋LR（clean，整組留出 → 每張影像用沒看過它那組的模型）打 logit。
- 種子：在這批影像裡，logit 前 k%（k = 0.5、1、2、4）當熱點；後 70% 當正常。先報種子本身的準確率。
- 第二輪：只用種子、在這批影像的特徵上重新訓練 LR（特徵 ROBUST＋FEATS），對全部模組判斷 → F1（門檻 0.5；也報「判出數量和第一輪 +100%」時的 F1）。
- 依據：Public 上偽彩色分支 P 0.85 → 種子品質可能比模擬好；這裡先確認方法本身有沒有用。
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from ceiling_train import ALL, _init, _feats, table  # noqa: E402,F401
from module_features import FEATS, ROBUST_FEATS  # noqa: E402
from pseudo_stress import load_data  # noqa: E402

CELLS = [("hot", 85), ("hot", 90), ("ironbow", 85), ("ironbow", 90)]
SEED_K = (0.5, 1, 2, 4)


def f1_at(y, p, thr):
    pred = p > thr
    tp = (pred & y).sum()
    P, R = tp / max(pred.sum(), 1), tp / max(y.sum(), 1)
    return (2 * P * R / (P + R) if P + R else 0.0), P, R, int(pred.sum())


def main():
    import hotspot_classifier as H
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    key = set(zip(sus.frame_id, sus.idx))
    n = len(load_data())
    with Pool(6, initializer=_init) as pool:
        base = table(pool, n, None, None)
        doms = {f"{cm} ceil{q}": table(pool, n, cm, q) for cm, q in CELLS}
    tr = base[[(f, i) not in key for f, i in zip(base.frame_id, base.idx)]]
    first = {k: H.make("lr").fit(tr[tr.fold != k][FEATS].values, tr[tr.fold != k].y.values) for k in "12345"}
    both = sorted(set(FEATS + ROBUST_FEATS))
    L = ["# E20 自我訓練（模擬偽彩色＋溫度上限；GT 只用來評分）", "",
         "| 模擬測試集 | 第一輪 F1（P／R，判出數） | 種子 k% | 種子準確率 | 第二輪 F1（P／R，判出數） |", "|---|---|---|---|---|"]
    for name, d in doms.items():
        y = d.y.values == 1
        logit = np.zeros(len(d))
        for k in "12345":
            m = (d.fold == k).values
            logit[m] = first[k].decision_function(d.loc[m, FEATS].values)
        p1 = 1 / (1 + np.exp(-logit))
        F, P, R, N = f1_at(y, p1, 0.5)
        head = f"| {name} | {F:.3f}（{P:.2f}／{R:.2f}，{N}） "
        for kk in SEED_K:
            hi = logit >= np.percentile(logit, 100 - kk)
            lo = logit <= np.percentile(logit, 70)
            seed_acc = y[hi].mean()
            X = np.vstack([d.loc[hi, both].values, d.loc[lo, both].values])
            yy = np.r_[np.ones(hi.sum()), np.zeros(lo.sum())]
            clf = H.make("lr").fit(X, yy)
            p2 = clf.predict_proba(d[both].values)[:, 1]
            F2, P2, R2, N2 = f1_at(y, p2, 0.5)
            L.append(head + f"| {kk} | {seed_acc:.2f} | {F2:.3f}（{P2:.2f}／{R2:.2f}，{N2}） |")
            head = "| | "
        print("\n".join(L[-len(SEED_K):]), flush=True)
    (PROJ / "reports" / "exp_E20_selftrain.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
