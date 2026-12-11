"""E24 偽彩色第二輪改用「排名取前 K%」（本機模擬；GT 只用來評分）。

  python tools/topk_sim.py     # → reports/exp_E24_topk.md（特徵表快取在 results/sim_cache/）

依據（11/23 四家討論的共識）：v22 第二輪 p2 > 0.5 只放出 2.2%；新增 130 片平均每片加權分約 0.77，遠高於損益點 F/2≈0.17
→ 照排名往下多取。K 要在本機決定，不在 Public 上掃。
- 模擬測試集：E20 的 4 格（hot／ironbow × 溫度上限 85／90）。測試的熱點比例比訓練高（估計 4.6%–7.5%），
  所以每格把負樣本隨機抽掉，做成熱點比例 1.66%（原樣）、5%、7.5% 三種（特徵先在整張影像上算好，抽樣不改特徵）。
- 第一輪 clean（FEATS，整組留出）→ 種子前 0.5%／後 70% → 第二輪 LR（FEATS＋ROBUST）——和 v22 相同。
- 輸出：第二輪排名取前 K%（K = 2.2、3、4、6、8、10），一律和第一輪判出的取聯集；報 F1、P、R，和「這一段新增的命中率」。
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

CELLS = [("hot", 85), ("hot", 90), ("ironbow", 85), ("ironbow", 90)]
PREVS = (None, 0.05, 0.075)
KS = (2.2, 3, 4, 6, 8, 10)
CACHE = PROJ / "results" / "sim_cache"


def tables():
    CACHE.mkdir(parents=True, exist_ok=True)
    need = [c for c in [(None, None)] + CELLS if not (CACHE / f"{c[0]}_{c[1]}.pkl").exists()]
    if need:
        n = len(load_data())
        with Pool(6, initializer=_init) as pool:
            for cm, q in need:
                t = table(pool, n, cm, q)
                tmp = CACHE / f"{cm}_{q}.tmp"
                t.to_pickle(tmp)
                tmp.replace(CACHE / f"{cm}_{q}.pkl")
                print("特徵表", cm, q, len(t), flush=True)
    return {c: pd.read_pickle(CACHE / f"{c[0]}_{c[1]}.pkl") for c in [(None, None)] + CELLS}


def prf(y, pred):
    tp = (pred & y).sum()
    P, R = tp / max(pred.sum(), 1), tp / max(y.sum(), 1)
    return (2 * P * R / (P + R) if P + R else 0.0), P, R


def main():
    import hotspot_classifier as H
    T = tables()
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    key = set(zip(sus.frame_id, sus.idx))
    base = T[(None, None)]
    tr = base[[(f, i) not in key for f, i in zip(base.frame_id, base.idx)]]
    first = {k: H.make("lr").fit(tr[tr.fold != k][FEATS].values, tr[tr.fold != k].y.values) for k in "12345"}
    both = sorted(set(FEATS + ROBUST_FEATS))
    rng = np.random.default_rng(0)
    L = ["# E24 偽彩色第二輪取前 K%（模擬；和第一輪取聯集；E8 可疑漏標不計分）", "",
         "格子：F1（P／R）；［］是比上一個 K 多出來那一段的命中率", ""]
    summary = {}
    for prev in PREVS:
        L += [f"## 熱點比例 {'原樣 1.66%' if prev is None else f'{prev:.1%}'}", "",
              "| 模擬集 | 第一輪 (>0) | v22 (p2>0.5) | " + " | ".join(f"K={k}%" for k in KS) + " |",
              "|---|---|---|" + "---|" * len(KS)]
        for cm, q in CELLS:
            d = T[(cm, q)]
            d = d[[(f, i) not in key for f, i in zip(d.frame_id, d.idx)]].reset_index(drop=True)
            if prev is not None:
                pos, neg = np.flatnonzero(d.y == 1), np.flatnonzero(d.y == 0)
                m = int(len(pos) * (1 - prev) / prev)
                d = d.iloc[np.sort(np.r_[pos, rng.choice(neg, min(m, len(neg)), replace=False)])].reset_index(drop=True)
            y = d.y.values == 1
            logit = np.zeros(len(d))
            for k in "12345":
                mk = (d.fold == k).values
                logit[mk] = first[k].decision_function(d.loc[mk, FEATS].values)
            hi = logit >= np.percentile(logit, 99.5)
            lo = logit <= np.percentile(logit, 70)
            X = d[both].values
            clf = H.make("lr").fit(np.vstack([X[hi], X[lo]]), np.r_[np.ones(hi.sum()), np.zeros(lo.sum())])
            s2 = clf.decision_function(X)
            p1 = logit > 0
            row = [f"{cm} ceil{q}", "{:.3f}（{:.2f}／{:.2f}）".format(*prf(y, p1)),
                   "{:.3f}（{:.2f}／{:.2f}）".format(*prf(y, p1 | (s2 > 0)))]
            prev_pred = p1 | (s2 > 0)
            order = np.argsort(-s2)
            for kk in KS:
                top = np.zeros(len(d), bool)
                top[order[:int(round(len(d) * kk / 100))]] = True
                pred = p1 | top
                new = pred & ~prev_pred
                band = y[new].mean() if new.any() else float("nan")
                F, P, R = prf(y, pred)
                summary.setdefault((prev, kk), []).append(F)
                summary.setdefault((prev, "v22"), []).append(prf(y, p1 | (s2 > 0))[0]) if kk == KS[0] else None
                row.append(f"{F:.3f}（{P:.2f}／{R:.2f}）［{band:.2f}］")
                prev_pred = pred
            L.append("| " + " | ".join(row) + " |")
            print(L[-1], flush=True)
        L.append("")
    L += ["## 4 格平均 F1", "", "| 熱點比例 | v22 | " + " | ".join(f"K={k}%" for k in KS) + " |", "|---|---|" + "---|" * len(KS)]
    for prev in PREVS:
        L.append(f"| {'1.66%' if prev is None else f'{prev:.1%}'} | {np.mean(summary[(prev, 'v22')]):.3f} | "
                 + " | ".join(f"{np.mean(summary[(prev, kk)]):.3f}" for kk in KS) + " |")
    (PROJ / "reports" / "exp_E24_topk.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[-5:]))


if __name__ == "__main__":
    main()
