"""E25b：NBR 特徵逐組加進去（用 nbr_eval 的快取表）→ reports/exp_E25b_ablate.md"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from module_features import FEATS, ROBUST_FEATS  # noqa: E402
from nbr_eval import CELLS, PREV, tables  # noqa: E402

GROUPS = {"無": [], "nb_d_mean": ["nb_d_mean"], "nb_d_p90": ["nb_d_p90"], "nb_z": ["nb_z"], "nb_rank": ["nb_rank"],
          "nb_hotfrac": ["nb_hotfrac"], "pl_res": ["pl_res_mean", "pl_res_p90"], "hc_frac": ["hc_frac"],
          "hc_big": ["hc_big"], "hc_n": ["hc_n"], "band_rng": ["band_rng"], "top5ge": ["top5ge"],
          "nb_z clip": ["nb_z_c"]}


def main():
    import hotspot_classifier as H
    T = tables()
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    key = set(zip(sus.frame_id, sus.idx))

    def clean(d):
        d = d[[(f, i) not in key for f, i in zip(d.frame_id, d.idx)]].reset_index(drop=True)
        d["nb_z_c"] = d.nb_z.clip(-5, 5)
        return d

    base = clean(T[(None, None)])
    rng = np.random.default_rng(0)
    sims = []
    for cm, q in CELLS[1:]:
        d = clean(T[(cm, q)])
        pos, neg = np.flatnonzero(d.y == 1), np.flatnonzero(d.y == 0)
        m = int(len(pos) * (1 - PREV) / PREV)
        sims.append(d.iloc[np.sort(np.r_[pos, rng.choice(neg, min(m, len(neg)), replace=False)])].reset_index(drop=True))
    L = ["# E25b NBR 特徵逐個加進第一輪（FEATS＋該特徵；第二輪 FEATS＋ROBUST＋該特徵）", "",
         "| 加的特徵 | 灰階 AP | 偽彩色 4 格第一輪 AP | 第二輪 AP |", "|---|---|---|---|"]
    for nm, g in GROUPS.items():
        f1, f2 = FEATS + g, sorted(set(FEATS + ROBUST_FEATS)) + g
        first = {k: H.make("lr").fit(base[base.fold != k][f1].values, base[base.fold != k].y.values) for k in "12345"}

        def oof(d):
            s = np.zeros(len(d))
            for k in "12345":
                mk = (d.fold == k).values
                s[mk] = first[k].decision_function(d.loc[mk, f1].values)
            return s
        gap = average_precision_score(base.y == 1, oof(base))
        a1, a2 = [], []
        for d in sims:
            y = d.y.values == 1
            lg = oof(d)
            hi, lo = lg >= np.percentile(lg, 99.5), lg <= np.percentile(lg, 70)
            X = d[f2].values
            clf = H.make("lr").fit(np.vstack([X[hi], X[lo]]), np.r_[np.ones(hi.sum()), np.zeros(lo.sum())])
            a1.append(average_precision_score(y, lg))
            a2.append(average_precision_score(y, clf.decision_function(X)))
        L.append(f"| {nm} | {gap:.3f} | {np.mean(a1):.3f} | {np.mean(a2):.3f} |")
        print(L[-1], flush=True)
    (PROJ / "reports" / "exp_E25b_ablate.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
