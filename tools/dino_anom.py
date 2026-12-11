"""DINOv2 同張影像異常分數（Gemini 11/25 方向 B；預訓練模型 facebook/dinov2-small，規則允許、報告揭露）。
每片模組透視校正成 224×112（長邊水平、保留原始 RGB）→ DINOv2 patch token（16×8）→
同張影像其他模組的 patch 當記憶庫，每個 patch 到記憶庫的最近餘弦距離（PatchCore 式），
模組分數 = patch 距離的最大值（dmax）和前 5 平均（dtop5）；另算 CLS 到同張最近 8 片的平均距離（dcls）。
  python tools/dino_anom.py --split test   → results/dino_test.csv（v25 偽彩色模組，框用 v25）
  python tools/dino_anom.py --split train  → results/dino_train.csv（訓練 IR，框用 GT，含 label 可算 AUROC）
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["test", "train"], required=True)
ap.add_argument("--model", default="facebook/dinov2-small")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--kfrac", type=float, default=0, help=">0：每個 patch 改跟第 k 近的模組比（k = max(1, (n-1)*kfrac)，上限 8），避免同張多個相似熱點互相抵消")
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.set_num_threads(max(1, os.cpu_count() - 2))
from transformers import AutoModel  # noqa: E402
model = AutoModel.from_pretrained(a.model).eval()
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
W, H = 224, 112


def order(q):
    c = q.mean(0); ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]); q = q[np.argsort(ang)]
    i = np.argmin(q.sum(1)); q = np.roll(q, -i, 0)
    if np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, 0)
    return q.astype(np.float32)


def crops(rgb, quads):
    out = []
    for q in quads:
        q = np.array(q, np.float32)
        if len(q) != 4:
            r = cv2.minAreaRect(q); q = cv2.boxPoints(r)
        M = cv2.getPerspectiveTransform(order(q), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
        out.append(cv2.warpPerspective(rgb, M, (W, H), flags=cv2.INTER_LINEAR))
    return np.stack(out)


@torch.no_grad()
def embed(cs):
    x = (cs.astype(np.float32) / 255 - MEAN) / STD
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    hs = model(pixel_values=x).last_hidden_state
    cls = torch.nn.functional.normalize(hs[:, 0], dim=-1); pt = torch.nn.functional.normalize(hs[:, 1:], dim=-1)
    return cls, pt


def score(cls, pt):
    n = len(cls); res = []
    for m in range(n):
        oth = [j for j in range(n) if j != m] or [m]
        if a.kfrac > 0 and len(oth) > 1:
            sim = torch.stack([(pt[m] @ pt[j].T).max(1).values for j in oth], 1)
            kk = int(min(8, max(1, len(oth) * a.kfrac)))
            d = 1 - sim.topk(kk, 1).values[:, -1]
        else:
            d = 1 - (pt[m] @ torch.cat([pt[j] for j in oth]).T).max(1).values
        dc = 1 - (cls[m] @ cls.T); dc[m] = 9
        k = min(8, n - 1) if n > 1 else 1
        res.append((d.max().item(), d.topk(min(5, len(d))).values.mean().item(), dc.topk(k, largest=False).values.mean().item()))
    return res


items = []  # (key, quads, labels)
if a.split == "test":
    v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
    keys = sorted(pd.read_csv(PROJ / "results" / "v25_pc_rank.csv").key.unique())
    for k in keys:
        items.append((k, PROJ / "data" / "9_30_test_set" / k, [o["points"] for o in v25[k]], [o["label"] for o in v25[k]]))
else:
    for f in sorted(glob.glob(str(PROJ / "data" / "9_16_train_set" / "train" / "IR" / "**" / "*.json"), recursive=True)):
        d = json.load(open(f, encoding="utf-8"))
        sh = [s for s in d["shapes"] if s["label"] in ("solar_panel", "hotspot")]
        img = glob.glob(str(PROJ / "data" / "9_16_train_set" / "train" / "IR" / "image" / (Path(f).stem + ".*")))
        if sh and img:
            items.append((Path(f).stem, img[0], [s["points"] for s in sh], [s["label"] for s in sh]))
if a.limit:
    items = items[:a.limit]
rows = []
for t, (k, p, quads, labs) in enumerate(items):
    rgb = np.asarray(Image.open(p).convert("RGB"))
    cs = crops(rgb, quads)
    cls, pt = [], []
    for b in range(0, len(cs), 64):
        c, q = embed(cs[b:b + 64]); cls.append(c); pt.append(q)
    for i, (s, lab) in enumerate(zip(score(torch.cat(cls), torch.cat(pt)), labs)):
        rows.append((k, i, lab, *s))
    if t % 20 == 0:
        print(f"{t}/{len(items)}", flush=True)
D = pd.DataFrame(rows, columns=["key", "idx", "label", "dmax", "dtop5", "dcls"])
D.to_csv(PROJ / "results" / f"dino_{a.split}{a.tag}.csv", index=False)
print("done", len(D))
