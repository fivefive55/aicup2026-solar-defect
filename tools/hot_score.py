"""YOLO 每片模組的「熱點機率」（不經 NMS）。
Ultralytics 的 NMS 每個候選框只留最高的那一類，面板機率較高時熱點分數就消失（E36 conf 0.001 也只出 53 個熱點框）。
這裡直接取模型輸出的每個候選框類別機率：對 v25 每片偽彩色模組，取和它 IoU ≥ 0.5 的候選框中
hot = 熱點機率最大值、ratio = 熱點／(熱點＋面板) 的最大值。偽彩色直接用彩色（E36 系列）或 --gray 轉灰階。
  python tools/hot_score.py --weights runs/seg_pcft40/last.pt --name e36 [--gray] [--device cpu]
輸出 results/hot_score_<name>.csv（key, idx, hot, ratio），可接 tools/yolo_check.py --csv。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "pack5080"))
import seg_utils  # noqa: E402
from seg_utils import is_pseudo_color, load_for_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gray", action="store_true")
    ap.add_argument("--invert", action="store_true", help="偽彩色改用 invert_auto（色表位置）轉灰階")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--match", choices=["cover", "both"], default="cover",
                    help="cover：候選框蓋住模組 ≥0.6；both：另外要求候選框 ≥0.5 落在模組內")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    seg_utils.KEEP_COLOR = not a.gray
    from ultralytics import YOLO
    from ultralytics.utils import ops
    m = YOLO(a.weights)
    v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
    rows, first = [], True
    keys = [k for k in sorted(v25) if "/IR/" in k]
    for n, k in enumerate(keys, 1):
        path = PROJ / "data" / "9_30_test_set" / k
        if not is_pseudo_color(np.asarray(Image.open(path).convert("RGB"))):
            continue
        bgr, _ = load_for_model(path, "IR")
        if a.invert:                          # Gemini 11/24：BT.601 壓扁高溫端（藍通道），改用色表位置反推的灰階
            from self_train_test import invert_auto
            bgr = np.ascontiguousarray(invert_auto(np.asarray(Image.open(path).convert("RGB")))[..., ::-1])
        if first:
            m.predict(bgr, imgsz=a.imgsz, device=a.device, verbose=False)   # 建 predictor
            first = False
        p = m.predictor
        im = p.preprocess([bgr])
        with torch.no_grad():
            out = p.model(im)
        y = out
        while isinstance(y, (list, tuple)):
            y = y[0]
        y = y[0].float()                       # (4+nc+nm, N)
        nc = len(m.names)
        xyxy = ops.xywh2xyxy(y[:4].T)
        xyxy = ops.scale_boxes(im.shape[2:], xyxy, bgr.shape[:2]).cpu().numpy()
        cls = y[4:4 + nc].T.cpu().numpy()      # 已經過 sigmoid
        hotp, panp = cls[:, 1], cls[:, 0]
        keep = np.maximum(hotp, panp) > 0.01
        B, hotp, panp = xyxy[keep], hotp[keep], panp[keep]
        for i, o in enumerate(v25[k]):
            if o["label"] not in ("hotspot", "solar_panel"):
                continue
            q = np.array(o["points"], float)
            x1, y1, x2, y2 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
            iw = np.clip(np.minimum(B[:, 2], x2) - np.maximum(B[:, 0], x1), 0, None)
            ih = np.clip(np.minimum(B[:, 3], y2) - np.maximum(B[:, 1], y1), 0, None)
            it = iw * ih
            # 用「候選框蓋住這片模組的比例」（不要求候選框不能比模組大）
            cover = it / ((x2 - x1) * (y2 - y1) + 1e-9)
            s = cover >= 0.6
            if a.match == "both":            # 框也要大部分落在這片模組裡，避免一個大框替好幾片取分（Codex／Fable 11/24）
                s &= it / ((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) + 1e-9) >= 0.5
            h = float(hotp[s].max()) if s.any() else 0.0
            r = float((hotp[s] / (hotp[s] + panp[s] + 1e-9)).max()) if s.any() else 0.0
            rows.append((k, i, round(h, 5), round(r, 5)))
        print(f"{n}/{len(keys)}", end="\r", flush=True)
    import pandas as pd
    D = pd.DataFrame(rows, columns=["key", "idx", "hot", "ratio"])
    D.to_csv(PROJ / "results" / f"hot_score_{a.name}.csv", index=False)
    print(f"\n{a.name}：{len(D)} 片模組，hot>0 {int((D.hot > 0).sum())}，hot 中位數 {D.hot.median():.4f}")


if __name__ == "__main__":
    main()
