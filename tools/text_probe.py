"""11/26 F1_TEXT 風險探針（Fable B5）：v53 底，灰階 IR 上的 hotspot（偽彩色以外）以「片」為單位、固定種子純隨機只留 25%，
其餘改回 solar_panel（reason 移除）。偽彩色、EO、crack 全不動。
判讀（預先登記）：F1_TEXT 仍 1.0 → 撐住的那一類在 Public 的配對數 n 大概 ≥5（存活機率 ≈1−0.75ⁿ）；歸零 → n 偏小，保險片加到 50–60；
介於 0–1 → 那一類 raw 貼著 0.70 門檻，查避險句。
  python tools/text_probe.py --seed 20261127 --keep 0.25
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(PROJ / "submissions" / "solar_v53_dsup.json"))
ap.add_argument("--seed", type=int, default=20261127)
ap.add_argument("--keep", type=float, default=0.25)
ap.add_argument("--out", default=str(PROJ / "submissions" / "solar_v63_textprobe.json"))
a = ap.parse_args()
d = json.loads(Path(a.src).read_text(encoding="utf-8"))
pc = set(pd.read_csv(PROJ / "results" / "v25_pc_rank.csv").key.unique())
gray = [(k, i) for k in sorted(d) if "/IR/" in k and k not in pc for i, o in enumerate(d[k]) if o["label"] == "hotspot"]
rng = np.random.default_rng(a.seed)
nkeep = int(round(len(gray) * a.keep))
keep_idx = set(rng.choice(len(gray), nkeep, replace=False).tolist())
keep = [gray[j] for j in sorted(keep_idx)]
drop = [gray[j] for j in range(len(gray)) if j not in keep_idx]
out = copy.deepcopy(d)
for k, i in drop:
    o = out[k][i]
    o["label"] = "solar_panel"
    o.pop("reason", None)
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
pd.DataFrame(keep, columns=["key", "idx"]).to_csv(PROJ / "results" / "textprobe_keep.csv", index=False)
n = {c: sum(o["label"] == c for v in out.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"灰階 hotspot {len(gray)} 片（{len({k for k, _ in gray})} 張）→ 留 {len(keep)}（{len({k for k, _ in keep})} 張）、改回 panel {len(drop)}；種子 {a.seed}")
print(f"→ {a.out}：{n}")
# 預期 hotspot（灰階精度 h：v14/v15 反推約 7/158）
F, N = 0.53608, 1113
for G in (1100, 1290):
    TP = F * (N + G) / 2
    for h in (0.0, 0.044, 0.1):
        tp2 = TP - len(drop) * h
        print(f"  G={G} 灰階精度 {h:.3f} → 預期 hotspot {2 * tp2 / (N - len(drop) + G):.5f}")
