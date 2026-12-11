"""E25 鄰近模組／去趨勢／熱區形狀特徵（NBR_FEATS）有沒有讓排序變好（本機；GT 只用來評分）。

  python tools/nbr_eval.py    # → reports/exp_E25_nbr.md（特徵表快取 results/sim_cache/nbr_*.pkl）

依據：11/23 探針 → 約 87% 熱點在偽彩色、框都有，問題只剩偽彩色模組的排序。
- 灰階（原圖）：5 折整組留出，clean LR，FEATS vs FEATS＋NBR → AP、F1（門檻 0.5）。
- 偽彩色模擬：E20 的 4 格（hot／ironbow × 溫度上限 85／90），熱點比例重抽到 7.5%；
  照 v25 的做法（第一輪 clean → 種子前 0.5%／後 70% → 第二輪 LR → 取前 K%，和第一輪聯集），
  舊特徵 vs 加 NBR（第一輪和第二輪都加）→ 第二輪分數的 AP、K=4%／6% 的 F1。
- 採用：灰階 AP 不掉超過 0.01，而且偽彩色 4 格平均 AP 和 K=4%／6% 的 F1 都上升。
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from ceiling_train import render  # noqa: E402
from module_features import FEATS, NBR_FEATS, ROBUST_FEATS, module_feats  # noqa: E402
from pseudo_stress import load_data  # noqa: E402

CELLS = [(None, None), ("hot", 85), ("hot", 90), ("ironbow", 85), ("ironbow", 90)]
COLS = sorted(set(FEATS + ROBUST_FEATS + NBR_FEATS))
CACHE = PROJ / "results" / "sim_cache"
PREV = 0.075
_D = None


def _init():
    global _D
    _D = load_data()


def _feats(args):
    i, cm, q = args
    fid, k, rgb, polys, y = _D[i]
    f = module_feats(render(rgb, cm, q), polys)
    return [(fid, j, k, int(y[j]), *[f[j][c] for c in COLS]) for j in range(len(f))]


def tables():
    CACHE.mkdir(parents=True, exist_ok=True)
    need = [c for c in CELLS if not (CACHE / f"nbr_{c[0]}_{c[1]}.pkl").exists()]
    if need:
        n = len(load_data())
        with Pool(6, initializer=_init) as pool:
            for cm, q in need:
                rows = [r for part in pool.map(_feats, [(i, cm, q) for i in range(n)], chunksize=8) for r in part]
                t = pd.DataFrame(rows, columns=["frame_id", "idx", "fold", "y", *COLS])
                tmp = CACHE / f"nbr_{cm}_{q}.tmp"
                t.to_pickle(tmp)
                tmp.replace(CACHE / f"nbr_{cm}_{q}.pkl")
                print("特徵表", cm, q, len(t), flush=True)
    return {c: pd.read_pickle(CACHE / f"nbr_{c[0]}_{c[1]}.pkl") for c in CELLS}


def prf(y, pred):
    tp = (pred & y).sum()
    P, R = tp / max(pred.sum(), 1), tp / max(y.sum(), 1)
    return 2 * P * R / (P + R) if P + R else 0.0


def main():
    import hotspot_classifier as H
    T = tables()
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    key = set(zip(sus.frame_id, sus.idx))

    def clean(d):
        return d[[(f, i) not in key for f, i in zip(d.frame_id, d.idx)]].reset_index(drop=True)

    base = clean(T[(None, None)])
    sets = {"舊": (FEATS, sorted(set(FEATS + ROBUST_FEATS))),
            "加 NBR": (FEATS + NBR_FEATS, sorted(set(FEATS + ROBUST_FEATS + NBR_FEATS)))}
    first = {nm: {k: H.make("lr").fit(base[base.fold != k][f1].values, base[base.fold != k].y.values) for k in "12345"}
             for nm, (f1, _) in sets.items()}

    def oof(d, nm):
        f1 = sets[nm][0]
        s = np.zeros(len(d))
        for k in "12345":
            m = (d.fold == k).values
            s[m] = first[nm][k].decision_function(d.loc[m, f1].values)
        return s

    L = ["# E25 鄰近／去趨勢／熱區形狀特徵（GT 框；E8 可疑漏標不計分）", "",
         "## 灰階 5 折整組留出（第一輪 clean）", "", "| 特徵 | AP | F1（>0） |", "|---|---|---|"]
    yb = base.y.values == 1
    for nm in sets:
        s = oof(base, nm)
        L.append(f"| {nm} | {average_precision_score(yb, s):.3f} | {prf(yb, s > 0):.3f} |")
    L += ["", f"## 偽彩色模擬（熱點比例 {PREV:.1%}；v25 做法）", "",
          "| 模擬集 | 特徵 | 第一輪 AP | 第二輪 AP | K=4% F1 | K=6% F1 |", "|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    agg = {nm: [] for nm in sets}
    for cm, q in CELLS[1:]:
        d = clean(T[(cm, q)])
        pos, neg = np.flatnonzero(d.y == 1), np.flatnonzero(d.y == 0)
        m = int(len(pos) * (1 - PREV) / PREV)
        d = d.iloc[np.sort(np.r_[pos, rng.choice(neg, min(m, len(neg)), replace=False)])].reset_index(drop=True)
        y = d.y.values == 1
        for nm, (_, f2) in sets.items():
            lg = oof(d, nm)
            hi, lo = lg >= np.percentile(lg, 99.5), lg <= np.percentile(lg, 70)
            X = d[f2].values
            clf = H.make("lr").fit(np.vstack([X[hi], X[lo]]), np.r_[np.ones(hi.sum()), np.zeros(lo.sum())])
            s2 = clf.decision_function(X)
            order = np.argsort(-s2)
            fk = []
            for kk in (4, 6):
                top = np.zeros(len(d), bool)
                top[order[:int(round(len(d) * kk / 100))]] = True
                fk.append(prf(y, top | (lg > 0)))
            r = [average_precision_score(y, lg), average_precision_score(y, s2), *fk]
            agg[nm].append(r)
            L.append(f"| {cm} ceil{q} | {nm} | " + " | ".join(f"{x:.3f}" for x in r) + " |")
            print(L[-1], flush=True)
    L += ["", "## 4 格平均", "", "| 特徵 | 第一輪 AP | 第二輪 AP | K=4% F1 | K=6% F1 |", "|---|---|---|---|---|"]
    for nm in sets:
        L.append(f"| {nm} | " + " | ".join(f"{x:.3f}" for x in np.mean(agg[nm], axis=0)) + " |")
    (PROJ / "reports" / "exp_E25_nbr.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
