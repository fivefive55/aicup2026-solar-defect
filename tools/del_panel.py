"""三通道探針的 B 組：把指定模組的 solar_panel 框整個刪掉（不改標、不動其他框），用 panel 分數量這批的熱點命中率。
（真熱點的 panel 框本來就是 panel 誤報，刪掉 panel P 上升；真 panel 被刪則 panel R 下降。Fable 11/24 設計，v26 驗算過。）
--csv 要有 key, idx（idx 是 v25 的物件序號）；--src 必須和 v25 的框一一對應（序號相同、框相同），只改標過的檔才行。
  python tools/del_panel.py --src submissions/solar_v43_psat_crack.json --csv <list.csv> --out submissions/solar_v44_xxx.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
d = json.loads(Path(a.src).read_text(encoding="utf-8"))
v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
L = pd.read_csv(a.csv)
drop = {}
for k, i in zip(L.key, L.idx):
    assert len(d[k]) == len(v25[k]) and d[k][i]["points"] == v25[k][i]["points"], (k, i)
    assert d[k][i]["label"] == "solar_panel", (k, i, d[k][i]["label"])
    drop.setdefault(k, set()).add(int(i))
for k, s in drop.items():
    d[k] = [o for j, o in enumerate(d[k]) if j not in s]
Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in d.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"刪 panel 框 {len(L)} 片（{len(drop)} 張）→ {a.out}；{n}")
