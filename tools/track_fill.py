"""12/02 晚：偽彩色實體模組軌跡補齊。訓練同一片實體模組跨影格標註一致（G02 99.5%、G04 99.3%），
所以 v98 裡「軌跡多數影格標熱點、少數沒標」的那幾張很可能是漏標。
A：--src 裡，長度 ≥ --min-n、熱點比例 ≥ --min-frac 的軌跡，把還是 solar_panel 的成員改標 hotspot。
軌跡來自 results/pc2_track.csv（v25 索引；這裡用中心距離 <5 px 確認對到同一框）。reason 用同軌跡已標熱點成員最常見的 reason。
  python tools/track_fill.py --src submissions/solar_v98_v97ins.json --out submissions/solar_v105_trackfill.json --min-frac 0.5
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--min-frac", type=float, default=0.5)
ap.add_argument("--min-n", type=int, default=3)
ap.add_argument("--drop-below", type=float, default=None, help="刪除版：熱點比例 < 這個值的軌跡，把已標 hotspot 的成員改回 solar_panel（不補）")
a = ap.parse_args()

d = json.loads(Path(a.src).read_text(encoding="utf-8"))
v25 = json.loads((PROJ / "submissions/solar_v25_topk4.json").read_text(encoding="utf-8"))
T = pd.read_csv(PROJ / "results/pc2_track.csv")
cen = lambda o: np.array(o["points"], float).mean(0)
ok = [i < len(d[k]) and np.abs(cen(d[k][i]) - cen(v25[k][i])).max() < 5 for k, i in zip(T.key, T.idx)]
print("對不上 v25 索引而略過：", len(T) - sum(ok))
T = T[ok].copy()
T["lab"] = [d[k][i]["label"] for k, i in zip(T.key, T.idx)]
T["hot"] = T.lab == "hotspot"
g = T.groupby("track")
T["f"] = g.hot.transform("mean"); T["n"] = g.hot.transform("size")
log = []
if a.drop_below is not None:
    sel = T[(T.n >= a.min_n) & (T.f < a.drop_below) & T.hot]
    for k, i, t, f, n in zip(sel.key, sel.idx, sel.track, sel.f, sel.n):
        o = d[k][i]; o["label"] = "solar_panel"; o.pop("reason", None)
        log.append((t, k, int(i), float(f), int(n)))
    sel = sel.iloc[0:0]
else:
    sel = T[(T.n >= a.min_n) & (T.f >= a.min_frac) & (T.lab == "solar_panel")]
for t, s in sel.groupby("track"):
    rs = Counter(d[k][i].get("reason") for k, i in zip(T[(T.track == t) & T.hot].key, T[(T.track == t) & T.hot].idx))
    reason = rs.most_common(1)[0][0]
    for k, i in zip(s.key, s.idx):
        d[k][i]["label"] = "hotspot"; d[k][i]["reason"] = reason
        log.append((t, k, int(i), float(s.f.iloc[0]), int(s.n.iloc[0])))
stem = Path(a.out).stem
pd.DataFrame(log, columns=["track", "key", "idx", "f", "n"]).to_csv(PROJ / f"results/trackfill_{stem}.csv", index=False)
Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in d.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"{'刪' if a.drop_below is not None else '補'} {len(log)} 片→ {a.out}：{n}")
