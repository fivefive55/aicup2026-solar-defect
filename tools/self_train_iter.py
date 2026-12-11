"""E23 多輪自我訓練（本機模擬；GT 只用來評分）。

  python tools/self_train_iter.py    # → reports/exp_E23_selftrain_iter.md

依據（11/22 Public）：v22（自我訓練一輪）新增的 130 片邊際 precision 約 0.8，外部偵測器（v23、v24）只有約 0.2
→ 要再提高 recall，先看「再多訓練幾輪」或「種子放大」在本機模擬上是否穩定加分。參數在這裡決定，不在 Public 上掃。

- 模擬測試集：原始灰階（種子品質高，接近測試偽彩色 P 0.85 的情況）＋ E20 的 4 格偽彩色＋溫度上限。
- 第一輪：FEATS＋LR（clean，整組留出）打 logit（同 E20 / v22）。
- 方法（第二輪起都只用這批影像自己的特徵 FEATS＋ROBUST，LR，門檻 0.5）：
  - fixed：每輪都用上一輪 logit 前 0.5% 當熱點、後 70% 當正常（v22 是 fixed 的第 2 輪）。
  - grow：第 3 輪起改用上一輪判成熱點（p > 0.5）的全部當熱點種子、上一輪 logit 後 70% 當正常。
- 報每一輪的 F1（P／R，判出數）；採用規則：在 5 格裡平均 F1 比 v22 方法（fixed 第 2 輪）高，而且沒有一格掉超過 0.01。
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from ceiling_train import _init, table  # noqa: E402
from module_features import FEATS, ROBUST_FEATS  # noqa: E402
from pseudo_stress import load_data  # noqa: E402

CELLS = [(None, None), ("hot", 85), ("hot", 90), ("ironbow", 85), ("ironbow", 90)]
ROUNDS = 4  # 第 1 輪是原分類器，第 2–4 輪是自我訓練


def f1_of(y, pred):
    tp = (pred & y).sum()
    P, R = tp / max(pred.sum(), 1), tp / max(y.sum(), 1)
    return (2 * P * R / (P + R) if P + R else 0.0), P, R, int(pred.sum())


def run(d, logit1, both, mode, H):
    y = d.y.values == 1
    X = d[both].values
    logit, pos = logit1, logit1 > 0
    out = [f1_of(y, pos)]
    for r in range(2, ROUNDS + 1):
        lo = logit <= np.percentile(logit, 70)
        if mode == "grow" and r >= 3:
            hi = pos & ~lo
        else:
            hi = logit >= np.percentile(logit, 99.5)
        clf = H.make("lr").fit(np.vstack([X[hi], X[lo]]), np.r_[np.ones(hi.sum()), np.zeros(lo.sum())])
        logit = clf.decision_function(X)
        pos = logit > 0
        out.append(f1_of(y, pos))
    return out


def main():
    import hotspot_classifier as H
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    key = set(zip(sus.frame_id, sus.idx))
    n = len(load_data())
    with Pool(6, initializer=_init) as pool:
        doms = {("原始灰階" if cm is None else f"{cm} ceil{q}"): table(pool, n, cm, q) for cm, q in CELLS}
    base = doms["原始灰階"]
    tr = base[[(f, i) not in key for f, i in zip(base.frame_id, base.idx)]]
    first = {k: H.make("lr").fit(tr[tr.fold != k][FEATS].values, tr[tr.fold != k].y.values) for k in "12345"}
    both = sorted(set(FEATS + ROBUST_FEATS))
    L = ["# E23 多輪自我訓練（GT 只用來評分；格子是 F1（P／R，判出數））", "",
         "| 模擬測試集 | 方法 | " + " | ".join(f"第 {r} 輪" for r in range(1, ROUNDS + 1)) + " |",
         "|---|---|" + "---|" * ROUNDS]
    score = {}
    for name, d in doms.items():
        logit1 = np.zeros(len(d))
        for k in "12345":
            m = (d.fold == k).values
            logit1[m] = first[k].decision_function(d.loc[m, FEATS].values)
        for mode in ("fixed", "grow"):
            res = run(d, logit1, both, mode, H)
            score[(name, mode)] = [r[0] for r in res]
            L.append(f"| {name} | {mode} | " + " | ".join("{:.3f}（{:.2f}／{:.2f}，{}）".format(*r) for r in res) + " |")
            print(L[-1], flush=True)
    L += ["", "## 和 v22 方法（fixed 第 2 輪）比", "", "| 方法／輪 | 5 格平均 F1 | 最差一格的差 |", "|---|---|---|"]
    ref = np.array([score[(nm, "fixed")][1] for nm in doms])
    for mode in ("fixed", "grow"):
        for r in range(ROUNDS):
            v = np.array([score[(nm, mode)][r] for nm in doms])
            L.append(f"| {mode} 第 {r + 1} 輪 | {v.mean():.3f} | {(v - ref).min():+.3f} |")
    (PROJ / "reports" / "exp_E23_selftrain_iter.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
