"""EO 每片模組的 crack 機率（不經 NMS，和 hot_score.py 同法）：v25 的 EO 模組（solar_panel／crack），
取和它 IoU ≥ 0.5 的候選框中 crack 機率最大值。用來找「差一點就過門檻」的 crack 候選，做 crack 探針（和 hotspot 探針同一次上傳，分數分開算）。
  python tools/crack_score.py --weights runs/seg_all100/last.pt --name all100
輸出 results/crack_score_<name>.csv（key, idx, label, crack）
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import load_for_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import ops  # noqa: E402

m = YOLO(a.weights)
ci = [k for k, v in m.names.items() if v == "crack"][0]
v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
rows, first = [], True
keys = [k for k in sorted(v25) if "/EO/" in k]
for n, k in enumerate(keys, 1):
    bgr, _ = load_for_model(PROJ / "data" / "9_30_test_set" / k, "EO")
    if first:
        m.predict(bgr, imgsz=1280, device=a.device, verbose=False); first = False
    p = m.predictor
    im = p.preprocess([bgr])
    with torch.no_grad():
        y = p.model(im)
    while isinstance(y, (list, tuple)):
        y = y[0]
    y = y[0].float()
    B = ops.scale_boxes(im.shape[2:], ops.xywh2xyxy(y[:4].T), bgr.shape[:2]).cpu().numpy()
    cp = y[4 + ci].cpu().numpy()
    keep = cp > 0.001
    B, cp = B[keep], cp[keep]
    for i, o in enumerate(v25[k]):
        if o["label"] not in ("solar_panel", "crack"):
            continue
        q = np.array(o["points"], float)
        x1, y1, x2, y2 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        iw = np.clip(np.minimum(B[:, 2], x2) - np.maximum(B[:, 0], x1), 0, None)
        ih = np.clip(np.minimum(B[:, 3], y2) - np.maximum(B[:, 1], y1), 0, None)
        it = iw * ih
        iou = it / ((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) + (x2 - x1) * (y2 - y1) - it + 1e-9)
        s = iou >= 0.5
        rows.append((k, i, o["label"], round(float(cp[s].max()) if s.any() else 0.0, 5)))
    print(f"{n}/{len(keys)}", end="\r", flush=True)
D = pd.DataFrame(rows, columns=["key", "idx", "label", "crack"])
D.to_csv(PROJ / "results" / f"crack_score_{a.name}.csv", index=False)
c = D[D.label == "crack"]
print(f"\nEO 模組 {len(D)}，v25 的 crack {len(c)} 片（分數中位數 {c.crack.median():.3f}、最低 {c.crack.min():.3f}）")
print("v25 沒標 crack 的模組，crack 機率 ≥0.3／0.1／0.05／0.02：",
      [int((D[D.label != 'crack'].crack >= t).sum()) for t in (0.3, 0.1, 0.05, 0.02)])
