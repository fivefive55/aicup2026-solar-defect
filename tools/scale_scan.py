"""12/02：框整體縮放掃描（折外）。照 geo_ens 流程：process → gt_relabel（只看幾何）→ 修框 → 每框以中心縮放 s，
分別量 IR hotspot、IR panel、EO panel、EO crack 的 TIoU。
  python tools/scale_scan.py --fold 2 --pred results/5080_pack2/out/val_pred_f2.json
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from evaluate import evaluate, load_gt  # noqa: E402
from geo_ens import THR, gt_relabel  # noqa: E402
from mask_refine import refine_all  # noqa: E402
from postprocess import process  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--fold", required=True)
ap.add_argument("--pred", required=True)
ap.add_argument("--scales", type=float, nargs="+", default=[0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03])
a = ap.parse_args()

rows = list(csv.DictReader(open(PROJ / "data/folds.csv", encoding="utf-8")))
groups = {r["frame_id"]: r["group"] for r in rows}
frames = [r["frame_id"] for r in rows if r["fold"] == a.fold]
root = PROJ / "data/9_16_train_set"
gt = load_gt(root, frames, groups)
cache = PROJ / f"results/scale_scan_f{a.fold}.pkl"
if cache.exists():
    q = pickle.loads(cache.read_bytes())
else:
    hedge = json.loads((PROJ / "reports/reasons_hedge.json").read_text(encoding="utf-8"))
    q = gt_relabel(process(json.loads(Path(a.pred).read_text(encoding="utf-8")), THR, hedge, 0.5), gt)
    q = refine_all(q, root, mode="part", drop=0.3, ss="eo")
    cache.write_bytes(pickle.dumps(q))


def scaled(q, s, mod, lab):
    out = {}
    for k, v in q.items():
        new = []
        for o in v:
            if f"/{mod}/" in k and o["label"] == lab and s != 1.0:
                p = np.array(o["points"], float); c = p.mean(0)
                o = dict(o); o["points"] = (c + (p - c) * s).tolist()
            new.append(o)
        out[k] = new
    return out


def sub(d, mod):
    return {k: v for k, v in d.items() if f"/{mod}/" in k}


print(f"第 {a.fold} 折 {len(gt)} 張")
for mod, lab, key in [("IR", "hotspot", "TIoU_hotspot"), ("IR", "solar_panel", "TIoU_solar_panel"),
                      ("EO", "solar_panel", "TIoU_solar_panel"), ("EO", "crack", "TIoU_crack")]:
    line = []
    for s in a.scales:
        r = evaluate(sub(scaled(q, s, mod, lab), mod), sub(gt, mod))
        line.append(f"{s:.2f}:{r.get(key) or 0:.4f}")
    print(f"{mod} {lab}: " + "  ".join(line), flush=True)
