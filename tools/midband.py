"""11/26 第 3 傳候選（Fable／Codex）：
- midband（Fable）：同張亮度名次 mean_pct 0.4–0.9、v25、dsup 600、bag300 都沒選、relarea>0.3，**在各亮度十分位內**依 dsup 名次輪流取，前 300 → results/p_midband300.csv
- wideonly（Codex）：dsup2-wide 前 300 扣掉 dsup 600、bag300 → results/p_wideonly.csv
並列出兩者和其他名單的重疊。
  python tools/midband.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
R = PROJ / "results"
S = lambda f: set(map(tuple, pd.read_csv(R / f)[["key", "idx"]].values))
d = pd.read_csv(R / "dsup_test.csv").merge(pd.read_csv(R / "v25_pc_rank.csv")[["key", "idx", "v25_hot"]], on=["key", "idx"])
d = d.merge(pd.read_csv(R / "pc_rgb_feats.csv")[["key", "idx", "mean_pct"]], on=["key", "idx"], how="left")
d = d.merge(pd.read_csv(R / "pc_feats_all.csv")[["key", "idx", "relarea"]], on=["key", "idx"])
d = d.merge(pd.read_csv(R / "dsup2_test.csv")[["key", "idx", "p_wide"]], on=["key", "idx"])
A = S("p_dsup300.csv"); d600 = S("p_dsupL_1_600.csv"); bag = S("p_bag300.csv")
kk = list(zip(d.key, d.idx))
d["inA"] = [t in A for t in kk]; d["in600"] = [t in d600 for t in kk]; d["inbag"] = [t in bag for t in kk]
U = d[~d.v25_hot.astype(bool) & ~d.in600 & ~d.inbag & (d.relarea > 0.3) & d.mean_pct.between(0.4, 0.9)].copy()  # 排除 dsup600、bag300：和 v56、v58 獨立
U["dec"] = np.floor(U.mean_pct * 10).clip(4, 8).astype(int)
U["r_in"] = U.groupby("dec").p.rank(ascending=False)
mid = U.sort_values(["r_in", "p"], ascending=[True, False]).head(300)
mid[["key", "idx"]].to_csv(R / "p_midband300.csv", index=False)
print(f"midband：候選 {len(U)} 片；取 300 片、{mid.key.nunique()} 張；每層 {mid.dec.value_counts().sort_index().to_dict()}；"
      f"在 dsup 301–600 {int(mid.in600.sum())}、在 bag300 {int(mid.inbag.sum())}")
V = d[~d.v25_hot.astype(bool) & (d.relarea > 0.3)].sort_values("p_wide", ascending=False).head(300)
W = V[~V.in600 & ~V.inbag]
W[["key", "idx"]].to_csv(R / "p_wideonly.csv", index=False)
print(f"wideonly：{len(W)} 片、{W.key.nunique()} 張；亮度中位 {W.mean_pct.median():.2f}")
ms, ws = set(zip(mid.key, mid.idx)), set(zip(W.key, W.idx))
print(f"midband ∩ wideonly {len(ms & ws)}；midband ∩ linkdsup {len(ms & S('p_linkdsup.csv'))}；wideonly ∩ linkdsup {len(ws & S('p_linkdsup.csv'))}")

