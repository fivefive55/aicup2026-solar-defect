"""檢查 hot_score 的取分方法：在訓練 IR（灰階、模型學過）上，被 hotspot 標籤蓋住的模組，熱點機率要明顯比其他模組高。
  python tools/hot_score_sanity.py --weights runs/seg_pcft40/last.pt [--n 40]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import load_for_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--n", type=int, default=40)
a = ap.parse_args()
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import ops  # noqa: E402

m = YOLO(a.weights)
L = PROJ / "data" / "yolo_seg" / "labels" / "IR"
files = [f for f in sorted(L.glob("*.txt")) if any(l.startswith("1 ") for l in f.read_text().splitlines())][:a.n]
pos, neg, first = [], [], True
for f in files:
    path = PROJ / "data" / "yolo_seg" / "images" / "IR" / f"{f.stem}.jpg"
    bgr, _ = load_for_model(path, "IR")
    H, W = bgr.shape[:2]
    if first:
        m.predict(bgr, imgsz=1280, device="cpu", verbose=False); first = False
    p = m.predictor
    im = p.preprocess([bgr])
    with torch.no_grad():
        y = p.model(im)
    while isinstance(y, (list, tuple)):
        y = y[0]
    y = y[0].float()
    B = ops.scale_boxes(im.shape[2:], ops.xywh2xyxy(y[:4].T), bgr.shape[:2]).numpy()
    hp = y[5].numpy()
    hots, pans = [], []
    for l in f.read_text().splitlines():
        v = l.split(); c = int(v[0])
        q = np.array(v[1:], float).reshape(-1, 2) * [W, H]
        bb = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())
        (hots if c == 1 else pans if c == 0 else []).append(bb)
    for (x1, y1, x2, y2) in hots:            # 熱點區域本身（訓練標籤裡熱點區不另標 panel）
        iw = np.clip(np.minimum(B[:, 2], x2) - np.maximum(B[:, 0], x1), 0, None)
        ih = np.clip(np.minimum(B[:, 3], y2) - np.maximum(B[:, 1], y1), 0, None)
        s = iw * ih / ((x2 - x1) * (y2 - y1) + 1e-9) >= 0.6
        pos.append(float(hp[s].max()) if s.any() else 0.0)
    for (x1, y1, x2, y2) in pans:
        iw = np.clip(np.minimum(B[:, 2], x2) - np.maximum(B[:, 0], x1), 0, None)
        ih = np.clip(np.minimum(B[:, 3], y2) - np.maximum(B[:, 1], y1), 0, None)
        s = iw * ih / ((x2 - x1) * (y2 - y1) + 1e-9) >= 0.6
        sc = float(hp[s].max()) if s.any() else 0.0
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        inside = any(h[0] <= cx <= h[2] and h[1] <= cy <= h[3] for h in hots)
        (pos if inside else neg).append(sc)
pos, neg = np.array(pos), np.array(neg)
auc = (pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()
print(f"訓練 IR {len(files)} 張：熱點區內模組 {len(pos)}（中位數 {np.median(pos):.3f}）、其他 {len(neg)}（中位數 {np.median(neg):.3f}），AUC {auc:.3f}")
