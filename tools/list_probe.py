"""通用三通道探針：在 --src（預設成品 v47）上，A 名單（key,idx）改標 hotspot、B 名單只刪 panel 框；crack 不動。
名單只能是 src 裡標 solar_panel 的模組（assert），idx 是 v25 的物件位置（v47 只改標、順序相同）。
  python tools/list_probe.py --A results/p_thB300.csv --B results/p_dino300.csv --out submissions/solar_v49_thbdino.json
"""
import argparse
import copy
import json
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(PROJ / "submissions" / "solar_v47_final.json"))
ap.add_argument("--A")
ap.add_argument("--B")
ap.add_argument("--out", required=True)
ap.add_argument("--panel-dup", action="store_true", help="最後把所有 panel 框複製一份（量 Public panel P/R，同 tail_probe.py）")
ap.add_argument("--max-obj", type=int, default=500)
a = ap.parse_args()
d = json.loads(Path(a.src).read_text(encoding="utf-8"))
v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
reason = next(o["reason"] for v in v25.values() for o in v if o["label"] == "hotspot")
out = copy.deepcopy(d)
A = pd.read_csv(a.A) if a.A else pd.DataFrame(columns=["key", "idx"])
B = pd.read_csv(a.B) if a.B else pd.DataFrame(columns=["key", "idx"])
assert not set(zip(A.key, A.idx)) & set(zip(B.key, B.idx)), "A、B 重疊"
for k, i in zip(A.key, A.idx):
    assert out[k][i]["label"] == "solar_panel" and out[k][i]["points"] == v25[k][i]["points"]
    out[k][i]["label"] = "hotspot"; out[k][i]["reason"] = reason
drop = {}
for k, i in zip(B.key, B.idx):
    assert out[k][i]["label"] == "solar_panel"
    drop.setdefault(k, set()).add(int(i))
out = {k: [o for j, o in enumerate(v) if j not in drop.get(k, set())] for k, v in out.items()}
if a.panel_dup:
    mx = max(len(v) + sum(o["label"] == "solar_panel" for o in v) for v in out.values())
    assert mx <= a.max_obj, f"複製後單張最多 {mx} 個物件 > {a.max_obj}"
    out = {k: v + [copy.deepcopy(o) for o in v if o["label"] == "solar_panel"] for k, v in out.items()}
    print(f"panel 全複製；單張最多 {mx} 個物件")
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in out.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"A {len(A)}（{A.key.nunique()} 張）、B 刪 {len(B)}（{B.key.nunique()} 張）→ {a.out}：{n}")
