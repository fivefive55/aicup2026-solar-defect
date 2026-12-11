"""11/26 Fable 建議的第 2 傳：dsup 中段 × 第二來源佐證。
- 排序同 rank_layers.py（v25 沒選、relarea > 0.3，依 dsup p 由高到低）。
- A = dsup 名次 601–1800，且在 thB300／dino300／dst300／wide300 任一份裡 → results/p_fuse269.csv
- B = thB300 裡 dsup 名次 > 1800 的模組（否決用，替 thB 外圍結案）→ results/p_thBout.csv
  python tools/fuse_layer.py
"""
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
R = PROJ / "results"
d = pd.read_csv(R / "dsup_test.csv").merge(pd.read_csv(R / "v25_pc_rank.csv"), on=["key", "idx"])
d = d.merge(pd.read_csv(R / "pc_feats_all.csv")[["key", "idx", "relarea"]], on=["key", "idx"])
U = d[~d.v25_hot.astype(bool) & (d.relarea > 0.3)].sort_values("p", ascending=False).reset_index(drop=True)
U["dr"] = U.index + 1
S = lambda f: set(map(tuple, pd.read_csv(R / f)[["key", "idx"]].values))
src = {n: S(f"p_{n}300.csv") for n in ("thB", "dino", "dst", "wide")}
U["nsrc"] = [sum((k, i) in L for L in src.values()) for k, i in zip(U.key, U.idx)]
A = U[(U.dr > 600) & (U.dr <= 1800) & (U.nsrc >= 1)]
inthB = pd.Series([(k, i) in src["thB"] for k, i in zip(U.key, U.idx)], index=U.index)
B = U[(U.dr > 1800) & inthB]
A[["key", "idx"]].to_csv(R / "p_fuse269.csv", index=False)
B[["key", "idx"]].to_csv(R / "p_thBout.csv", index=False)
print(f"A 佐證層 {len(A)} 片、{A.key.nunique()} 張（≥2 來源 {(A.nsrc >= 2).sum()}；601–1200 有 {(A.dr <= 1200).sum()}）")
print(f"B thB 外圍 {len(B)} 片、{B.key.nunique()} 張")
