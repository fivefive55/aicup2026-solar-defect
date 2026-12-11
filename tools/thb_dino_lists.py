"""11/25 清晨（12/04 從對話紀錄找回原程式、存成檔）：v49 探針的兩份名單。
A＝v25 沒選、非小框、mean_pct ≥0.4 的模組中，同亮度層藍通道 top-hat 名次（thB_s）前 300；
B＝扣掉 A 之後，DINOv2 同張異常分數 dtop5 前 300。
輸入 results/pc_rgb_feats.csv、results/dino_test.csv（tools/dino_anom.py）、results/yolo_check_st1g.csv、v25；
輸出 results/p_thB300.csv、results/p_dino300.csv。
  python tools/thb_dino_lists.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")
v25 = json.load(open(PROJ / "submissions/solar_v25_topk4.json", encoding="utf-8"))
F = pd.read_csv(PROJ / "results/pc_rgb_feats.csv")
Dn = pd.read_csv(PROJ / "results/dino_test.csv")[["key", "idx", "dtop5"]]
G = pd.read_csv(PROJ / "results/yolo_check_st1g.csv")[["key", "idx", "grp"]]
D = F.merge(Dn, on=["key", "idx"]).merge(G, on=["key", "idx"], how="left")


def area(k, i):
    q = np.array(v25[k][i]["points"], float)
    return (q[:, 0].max() - q[:, 0].min()) * (q[:, 1].max() - q[:, 1].min())


D["area"] = [area(k, i) for k, i in zip(D.key, D.idx)]
D["small"] = (D.area < 0.5 * D.groupby("key").area.transform("median")) | D.thB.isna()
D["lay"] = pd.qcut(D.mL, 5, labels=False); D["thB_s"] = D.groupby("lay").thB.rank(pct=True)
C = D[~D.v25_hot & ~D.small]
A = C[C.mean_pct >= 0.4].sort_values("thB_s", ascending=False).head(300)
B = C.drop(A.index).sort_values("dtop5", ascending=False).head(300)
A[["key", "idx", "thB_s", "mean_pct"]].to_csv(PROJ / "results/p_thB300.csv", index=False)
B[["key", "idx", "dtop5", "mean_pct"]].to_csv(PROJ / "results/p_dino300.csv", index=False)
print("存 p_thB300", len(A), "、p_dino300", len(B))
