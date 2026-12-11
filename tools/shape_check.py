"""框形狀準度（免費，只用訓練資料）：5 折留出 YOLO 預測中，每個 IR GT（hotspot／solar_panel）和交集最大的預測框（不分類別）的 IoU。
TIoU 對抓對的熱點也是按 IoU 計分，所以 IoU 中位數就是「抓對了還能拿多少分」的上限。
  python tools/shape_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from evaluate import iou, inter, to_poly  # noqa: E402

res = {"hotspot": [], "solar_panel": []}
for k in range(1, 6):
    p = PROJ / ("results/5080_f1/out/val_pred_f1.json" if k == 1 else f"results/5080_pack2/out/val_pred_f{k}.json")
    pred = json.loads(p.read_text(encoding="utf-8"))
    for key, objs in pred.items():
        if "/IR/" not in key:
            continue
        fid = Path(key).stem
        gt = json.loads((PROJ / "data/9_16_train_set/train/IR/label" / f"{fid}.json").read_text(encoding="utf-8"))
        ps = [to_poly(o["points"]) for o in objs]
        ps = [q for q in ps if q is not None]
        for s in gt["shapes"]:
            if s["label"] not in res:
                continue
            g = to_poly(s["points"])
            if g is None:
                continue
            best = max(ps, key=lambda q: inter(g, q), default=None)
            res[s["label"]].append(iou(g, best) if best is not None and inter(g, best) > 0 else 0.0)
for c, v in res.items():
    v = np.array(v)
    print(f"{c}: {len(v)} 個 GT，最佳預測框 IoU 中位數 {np.median(v):.3f}、平均 {v.mean():.3f}、"
          f"<0.5 的比例 {(v < 0.5).mean():.2f}、四分位 {np.percentile(v, [25, 75]).round(3).tolist()}")
