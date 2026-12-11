"""11/25 清晨（12/04 從對話紀錄找回原程式、存成檔）：偽彩色每片模組的亮度與藍通道特徵。
mL＝亮度平均；conB／conL＝藍通道／亮度 p99−中位；thB＝藍通道 7x7 top-hat 的 p99；mean_pct＝同張 mL 名次。
輸入 v25、results/v25_pc_rank.csv、測試影像；輸出 results/pc_rgb_feats.csv。
  python tools/pc_rgb_feats.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")
v = json.load(open(PROJ / "submissions/solar_v25_topk4.json", encoding="utf-8"))
R = pd.read_csv(PROJ / "results/v25_pc_rank.csv")
rows = []
for k, g in R.groupby("key"):
    rgb = np.asarray(Image.open(PROJ / "data/9_30_test_set" / k).convert("RGB")).astype(np.float32)
    L = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]; B = rgb[..., 2]
    th = cv2.morphologyEx(B, cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
    for i, o in enumerate(v[k]):
        m = np.zeros(L.shape, np.uint8); cv2.fillPoly(m, [np.array(o["points"], np.int32)], 1)
        m = cv2.erode(m, np.ones((5, 5), np.uint8)).astype(bool)
        if m.sum() < 20:
            rows.append((k, i, np.nan, np.nan, np.nan, np.nan)); continue
        rows.append((k, i, L[m].mean(), np.percentile(B[m], 99) - np.median(B[m]), np.percentile(th[m], 99),
                     np.percentile(L[m], 99) - np.median(L[m])))
D = pd.DataFrame(rows, columns=["key", "idx", "mL", "conB", "thB", "conL"]).merge(R[["key", "idx", "rank", "v25_hot"]], on=["key", "idx"])
D["mean_pct"] = D.groupby("key").mL.rank(pct=True)
D.to_csv(PROJ / "results/pc_rgb_feats.csv", index=False)
print("存 results/pc_rgb_feats.csv", len(D))
