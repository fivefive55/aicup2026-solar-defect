"""crack 探針：把 EO 上 crack 機率（tools/crack_score.py，不經 NMS）≥ 門檻、但 v25 標成 solar_panel 的模組改標 crack。
和 hotspot 探針放在同一份上傳檔（hotspot／crack／panel 分開計分），一次量兩件事（使用者 11/24 建議）。
理由文字用 v25 crack 的同一句（全部 52 片都是同一句，F1_TEXT 不受影響）。
  python tools/add_crack.py --src submissions/solar_v32_psat.json --th 0.1 --out submissions/solar_v43_psat_crack.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--th", type=float, default=0.1)
ap.add_argument("--th-max", type=float, default=9.0, help="只取 < 這個值（量下一層用，例如 0.01–0.1）")
ap.add_argument("--csv", default=str(PROJ / "results" / "crack_score_all100.csv"))
a = ap.parse_args()
d = json.loads(Path(a.src).read_text(encoding="utf-8"))
v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
reason = next(o["reason"] for v in v25.values() for o in v if o["label"] == "crack")
D = pd.read_csv(a.csv)
R = D[(D.label == "solar_panel") & (D.crack >= a.th) & (D.crack < a.th_max)]
R.to_csv(Path(a.out).with_suffix(".crack.csv"), index=False)
for k, i in zip(R.key, R.idx):
    assert d[k][i]["label"] == "solar_panel" and d[k][i]["points"] == v25[k][i]["points"]
    d[k][i]["label"] = "crack"; d[k][i]["reason"] = reason
Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in d.values() for o in v) for c in ("hotspot", "crack")}
print(f"crack 機率 ≥{a.th}：改標 {len(R)} 片（{R.key.nunique()} 張）→ {a.out}；hotspot {n['hotspot']}、crack {n['crack']}")
