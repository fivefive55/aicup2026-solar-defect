"""11/30：灰階換框（spot_top1.py --drop-old）後，把 55 片保險片改回 hotspot（v75 拿掉它們，Public F1_TEXT 歸零）。
spot_top1 只改標籤、不改框的數量和順序，所以 insure_spread.py 存的修框後位置（results/ins55_pos_<成品>.csv）可以直接用。
  python tools/keep_ins.py --src 換框後.json --pos results/ins55_pos_solar_v82_pcboth.csv --out submissions/solar_v83_swapins.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--pos", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

d = json.loads(Path(a.src).read_text(encoding="utf-8"))
hot = next(o for v in d.values() for o in v if o["label"] == "hotspot")
P = pd.read_csv(a.pos)
n_back = 0
for k, i in zip(P.key, P.idx):
    o = d[k][i]
    assert o["label"] in ("solar_panel", "hotspot")
    if o["label"] == "solar_panel":
        o["label"] = "hotspot"; o["reason"] = hot["reason"]; n_back += 1
Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in d.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"保險片 {len(P)} 片，改回 hotspot {n_back} 片（其餘本來就是 spot 第 1 名）→ {a.out}：{n}")
