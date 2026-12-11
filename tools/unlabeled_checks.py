"""11/26 Fable 第二輪的兩個無標註檢查（只用測試影像統計，不看圖、不用 Public）：
1. 框聯集 ÷ 非黑面積、框落在黑區的比例：偽彩色 vs 灰階 IR、EO（看小模組的框是否系統性偏大／偏小）。
2. 偽彩色影像裡 dsup 分數前幾名是否在空間上成串：每張取前 5，算「前 5 名彼此是最近鄰」的比例，和隨機打亂分數 200 次比較。
  python tools/unlabeled_checks.py
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
R = PROJ / "results"
v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
pc = set(pd.read_csv(R / "v25_pc_rank.csv").key.unique())
root = PROJ / "data" / "9_30_test_set"

rows = []
for k, objs in v25.items():
    img = cv2.imdecode(np.fromfile(str(root / k), np.uint8), cv2.IMREAD_COLOR)
    nb = img.max(axis=2) > 8
    m = np.zeros(nb.shape, np.uint8)
    for o in objs:
        cv2.fillPoly(m, [np.round(np.array(o["points"])).astype(np.int32)], 1)
    m = m.astype(bool)
    grp = "EO" if "/EO/" in k else ("IR偽彩色" if k in pc else "IR灰階")
    rows.append((grp, m.sum() / max(nb.sum(), 1), (m & ~nb).sum() / max(m.sum(), 1), (nb & ~m).sum() / max(nb.sum(), 1)))
D = pd.DataFrame(rows, columns=["grp", "框聯集/非黑", "框在黑區比例", "非黑沒被蓋"])
print(D.groupby("grp").median().round(4).to_string())

# 2. 成串檢定
d = pd.read_csv(R / "dsup_test.csv")
res_obs, res_null = [], []
rng = np.random.default_rng(0)
for k, g in d.groupby("key"):
    pts = np.array([np.mean(v25[k][i]["points"], 0) for i in g.idx])
    if len(pts) < 20:
        continue
    D2 = np.linalg.norm(pts[:, None] - pts[None], axis=2); np.fill_diagonal(D2, np.inf)
    nn = D2.argsort(1)[:, :4]   # 4 個最近鄰
    def frac(score):
        top = set(np.argsort(-score)[:5])
        return np.mean([len(top & set(nn[i])) > 0 for i in top])
    s = g.p.values
    res_obs.append(frac(s))
    res_null.append(np.mean([frac(rng.permutation(s)) for _ in range(200)]))
print(f"偽彩色每張 dsup 前 5 名「至少一個 4 近鄰也在前 5」的比例：實際 {np.mean(res_obs):.3f}、隨機打亂 {np.mean(res_null):.3f}（{len(res_obs)} 張）")
