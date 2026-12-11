"""11/26（Codex 建議）：跨視角配對改從 dsup 前 300（Public 命中 0.53）出發。
同 link_consist.py 的 SIFT＋單應配對；種子 = dsup 前 300（可加 v22 core），列出對應模組裡
v25 沒選、不在 dsup 600、不在 bag300 的 → results/p_linkdsup.csv（附 dsup 名次、種子數）。
  python tools/link_dsup.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from seq_smooth import CFG, build_links  # noqa: E402

CFG.update(feat="sift", ncand=5)
R = PROJ / "results"


def gray(rgb):
    return np.clip(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2], 0, 255).astype(np.uint8)


v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
Rk = pd.read_csv(R / "v25_pc_rank.csv")
keys = sorted(Rk.key.unique())
grays = [gray(np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))) for k in keys]
polys = [[np.asarray(o["points"], np.float32) for o in v25[k]] for k in keys]
links, npairs = build_links(grays, polys)
S = lambda f: set(map(tuple, pd.read_csv(R / f)[["key", "idx"]].values))
seedA = S("p_dsup300.csv")
core = set(zip(Rk.key[Rk.v22_hot], Rk.idx[Rk.v22_hot]))
taken = set(zip(Rk.key[Rk.v25_hot], Rk.idx[Rk.v25_hot])) | S("p_dsupL_1_600.csv") | S("p_bag300.csv")
d = pd.read_csv(R / "dsup_test.csv").merge(Rk[["key", "idx", "v25_hot"]], on=["key", "idx"])
u = ~d.v25_hot.astype(bool)
d.loc[u, "dr"] = d.loc[u, "p"].rank(ascending=False)
dr = dict(zip(zip(d.key, d.idx), d.dr))
rows = []
for i, L in enumerate(links):
    for a, j, b in L:
        src = (keys[i], a); dst = (keys[j], b)
        if src in seedA:
            rows.append((*dst, "dsupA", dst in taken))
        elif src in core:
            rows.append((*dst, "core", dst in taken))
D = pd.DataFrame(rows, columns=["key", "idx", "seed", "taken"])
print(f"影像對 {npairs}")
for s in ("dsupA", "core"):
    x = D[D.seed == s].drop_duplicates(["key", "idx"])
    print(f"種子 {s}: 對應模組 {len(x)}，已在 v25／dsup600／bag300 {int(x.taken.sum())}（{x.taken.mean():.2f}）")
N = D[~D.taken].groupby(["key", "idx"]).agg(nseed=("seed", "size"), seeds=("seed", lambda s: ",".join(sorted(set(s))))).reset_index()
N["dr"] = [dr.get((k, i), np.nan) for k, i in zip(N.key, N.idx)]
N = N.sort_values(["nseed", "dr"], ascending=[False, True])
N.to_csv(R / "p_linkdsup.csv", index=False)
print(f"新候選 {len(N)} 片、{N.key.nunique()} 張；dsup 名次中位 {N.dr.median():.0f}；來源 {N.seeds.value_counts().to_dict()}")
