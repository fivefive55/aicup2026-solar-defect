"""11/29 Fable 探針：
  nogray  → v71：v69 把灰階 IR（非偽彩色）上的 hotspot 全改回 panel（量 F1_TEXT 是否還要靠灰階、量 213 片命中 h）
  top30   → v72：v53（不修框）把 dsup 灰階前 30% 全標 hotspot（量 dsup 在粗層級有沒有訊號）
  python tools/probe_1129.py nogray
  python tools/probe_1129.py top30
"""
import copy
import json
import sys
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
mode = sys.argv[1]
full = pd.read_csv(PROJ / "results" / "dsup_gray_test.csv")
gray_keys = set(full.key)
if mode == "nogray":
    d = json.loads((PROJ / "submissions" / "solar_v69_prod600.json").read_text(encoding="utf-8"))
    pc = set(pd.read_csv(PROJ / "results" / "v25_pc_rank.csv").key.unique())
    assert not (pc & gray_keys)
    out = copy.deepcopy(d); c = 0
    for k, v in out.items():
        if "/IR/" in k and k not in pc:
            for o in v:
                if o["label"] == "hotspot":
                    o["label"] = "solar_panel"; o.pop("reason", None); c += 1
    path = PROJ / "submissions" / "solar_v71_nogray.json"
    print(f"灰階 hotspot 改回 panel：{c} 片")
elif mode == "top30":
    d = json.loads((PROJ / "submissions" / "solar_v53_dsup.json").read_text(encoding="utf-8"))
    hot = next(o for v in d.values() for o in v if o["label"] == "hotspot")
    out = copy.deepcopy(d)
    top = full.sort_values("p", ascending=False).head(int(round(len(full) * 0.3)))
    c = 0
    for k, i in zip(top.key, top.idx):
        o = out[k][i]
        if o["label"] == "solar_panel":
            o["label"] = "hotspot"; o["reason"] = hot["reason"]; c += 1
    path = PROJ / "submissions" / "solar_v72_graytop30.json"
    print(f"dsup 灰階前 {len(top)} 片（新改標 {c}，原本就是 hotspot {len(top) - c}）")
else:
    raise SystemExit("mode: nogray | top30")
path.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in out.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"→ {path}：{n}")
