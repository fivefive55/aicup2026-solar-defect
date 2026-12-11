"""依某個分數欄，在 v25 沒選、relarea > 0.3 的偽彩色模組裡排序，切出名次層名單（key,idx）。
  python tools/rank_layers.py --csv results/dsup_test.csv --col p --cuts 600 900 1200 --prefix p_dsup
  → results/p_dsup_601_900.csv、results/p_dsup_901_1200.csv；--check 驗證和既有 p_dsup300/600 一致
"""
import argparse
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
R = PROJ / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--col", required=True)
ap.add_argument("--cuts", nargs="+", type=int, required=True, help="層的邊界，例如 0 300 600 900")
ap.add_argument("--prefix", required=True)
ap.add_argument("--exclude", nargs="*", default=[], help="先排除這些名單裡的模組再排序")
a = ap.parse_args()
d = pd.read_csv(PROJ / a.csv).merge(pd.read_csv(R / "v25_pc_rank.csv"), on=["key", "idx"])
d = d.merge(pd.read_csv(R / "pc_feats_all.csv")[["key", "idx", "relarea"]], on=["key", "idx"])
U = d[~d.v25_hot.astype(bool) & (d.relarea > 0.3)]
for f in a.exclude:
    ex = set(map(tuple, pd.read_csv(PROJ / f)[["key", "idx"]].values))
    U = U[[(k, i) not in ex for k, i in zip(U.key, U.idx)]]
U = U.sort_values(a.col, ascending=False).reset_index(drop=True)
for lo, hi in zip(a.cuts[:-1], a.cuts[1:]):
    out = R / f"{a.prefix}_{lo + 1}_{hi}.csv"
    U.iloc[lo:hi][["key", "idx"]].to_csv(out, index=False)
    print(f"{lo + 1}–{hi}: {hi - lo} 片、{U.iloc[lo:hi].key.nunique()} 張 → {out.name}")
