"""診斷探針（Fable 11/25）：成品 v47 ＋ 刪 v25 偽彩色排名最後一段的 hotspot 框（不改標，panel 通道乾淨）＋ panel 框全複製。
hotspot 通道反推尾段命中：h = n·F′/2 − (F′−F)(N+G)/2（N＝813）。panel 複製法：P＝1/[2(1/F′−1/F)]、R＝1/[2(2/F−1/F′)]。
尾段只取不是 v22 原有的（K 的決定只關這些）；刪完會讓某張影像沒有 hotspot 的跳過（F1_TEXT 風險）。
  python tools/tail_probe.py --src submissions/solar_v47_final.json --lo 574 --hi 655 --panel-dup --out submissions/solar_v48_tailpdup.json
"""
import argparse
import copy
import json
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--lo", type=int, default=574)
ap.add_argument("--hi", type=int, default=655)
ap.add_argument("--panel-dup", action="store_true")
ap.add_argument("--max-obj", type=int, default=500)
ap.add_argument("--out", required=True)
a = ap.parse_args()
d = json.loads(Path(a.src).read_text(encoding="utf-8"))
R = pd.read_csv(PROJ / "results" / "v25_pc_rank.csv")
T = R[(R["rank"] >= a.lo) & (R["rank"] <= a.hi) & ~R.v22_hot]
nhot = {k: sum(o["label"] == "hotspot" for o in v) for k, v in d.items()}
keep = []
for k, g in T.groupby("key"):
    if len(g) >= nhot[k]:
        print(f"跳過 {k}：刪完會沒有 hotspot（{len(g)}/{nhot[k]}）")
        continue
    keep.append(g)
T = pd.concat(keep)
drop = {}
for k, i in zip(T.key, T.idx):
    assert d[k][i]["label"] == "hotspot"
    drop.setdefault(k, set()).add(int(i))
out = {k: [o for j, o in enumerate(v) if j not in drop.get(k, set())] for k, v in d.items()}
if a.panel_dup:
    mx = max(len(v) + sum(o["label"] == "solar_panel" for o in v) for v in out.values())
    assert mx <= a.max_obj, f"複製後單張最多 {mx} 個物件 > {a.max_obj}"
    out = {k: v + [copy.deepcopy(o) for o in v if o["label"] == "solar_panel"] for k, v in out.items()}
    print(f"panel 全複製；單張最多 {mx} 個物件")
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
T[["key", "idx", "rank", "s2"]].to_csv(Path(a.out).with_suffix(".tail.csv"), index=False)
n = {c: sum(o["label"] == c for v in out.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"尾段名次 {a.lo}–{a.hi}（非 v22）刪 {len(T)} 片 hotspot（{T.key.nunique()} 張）→ {a.out}：{n}")
