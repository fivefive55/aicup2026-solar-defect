"""檢查「框外填黑」：非黑像素和標註多邊形聯集的重合程度，以及連通塊能否直接分出單一模組。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent / "data" / "9_16_train_set" / "train"
THR = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def check(mod):
    cov, purity, one2one, n_gt_total = [], [], 0, 0
    for lf in sorted((ROOT / mod / "label").glob("*.json")):
        d = json.loads(lf.read_text(encoding="utf-8"))
        img = np.asarray(Image.open(ROOT / mod / "image" / (lf.stem + ".jpg")).convert("RGB"))  # cv2 讀不了中文路徑
        nonblack = img.max(axis=2) > THR
        gt = np.zeros(nonblack.shape, np.uint8)
        for s in d["shapes"]:
            cv2.fillPoly(gt, [np.round(np.array(s["points"])).astype(np.int32)], 1)
        gt = gt.astype(bool)
        cov.append((nonblack & gt).sum() / max(gt.sum(), 1))       # GT 內有多少是非黑
        purity.append((nonblack & gt).sum() / max(nonblack.sum(), 1))  # 非黑有多少落在 GT 內
        # 連通塊數 vs GT 數
        n, _ = cv2.connectedComponents((nonblack & gt).astype(np.uint8))
        n_gt_total += len(d["shapes"])
        one2one += (n - 1) == len(d["shapes"])
    k = len(cov)
    print(f"{mod}: 影像 {k}, GT 內非黑比例 平均 {np.mean(cov):.4f} 最低 {np.min(cov):.4f}; "
          f"非黑落在 GT 內比例 平均 {np.mean(purity):.4f} 最低 {np.min(purity):.4f}; "
          f"連通塊數=GT 數 的影像 {one2one}/{k}")


for m in ("EO", "IR"):
    check(m)
