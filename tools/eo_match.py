"""測試和訓練是不是拍同一個案場（Opus 11/24 建議）：用 EO 影像（不受色表影響）比。
每張測試 EO（先看偽彩色 IR 對應的那 200 張，再看全部）找縮圖最像的前 5 張訓練 EO → ORB＋RANSAC 單應內點比例。
對照：測試對測試（E29：偽彩色 IR 之間 47% 有 > 0.3）、訓練組內（G04 84%）。只輸出統計和配對表 results/eo_match.csv，不看影像。
  python tools/eo_match.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import is_pseudo_color  # noqa: E402

TE = PROJ / "data" / "9_30_test_set" / "test"
TR = PROJ / "data" / "9_16_train_set" / "train"
orb = cv2.ORB_create(2000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def load(p, w=640):
    g = np.asarray(Image.open(p).convert("L"))
    s = w / g.shape[1]
    return cv2.resize(g, (w, int(g.shape[0] * s)), interpolation=cv2.INTER_AREA)


def thumb(g):
    t = cv2.resize(g, (48, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (t - t.mean()) / (t.std() + 1e-6) / np.sqrt(t.size)


def inl(a, b):
    ka, da = a; kb, db = b
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return 0.0, 0
    m = bf.match(da, db)
    if len(m) < 20:
        return 0.0, len(m)
    pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
    H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 5.0)
    return (float(mask.sum()) / len(m), int(mask.sum())) if mask is not None else (0.0, 0)


def main():
    trp = sorted((TR / "EO" / "image").glob("*.jpg"))
    tep = sorted((TE / "EO" / "image").glob("*.jpg"))
    pseudo = {p.name for p in (TE / "IR" / "image").glob("*.jpg") if is_pseudo_color(np.asarray(Image.open(p).convert("RGB")))}
    print(f"訓練 EO {len(trp)}、測試 EO {len(tep)}（偽彩色 IR 對應 {len(pseudo)}）", flush=True)
    trg = [load(p) for p in trp]
    trT = np.stack([thumb(g) for g in trg]); trK = [orb.detectAndCompute(g, None) for g in trg]
    rows = []
    for i, p in enumerate(tep):
        g = load(p); k = orb.detectAndCompute(g, None)
        sim = trT @ thumb(g)
        best = (0.0, 0, -1)
        for j in np.argsort(-sim)[:5]:
            r, n = inl(k, trK[j])
            if r > best[0]:
                best = (r, n, j)
        rows.append({"test": p.name, "pseudo": p.name in pseudo, "best_train": trp[best[2]].name if best[2] >= 0 else "",
                     "inlier_ratio": best[0], "inliers": best[1], "thumb_sim": float(sim.max())})
        if i % 100 == 0:
            print(i, flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(PROJ / "results" / "eo_match.csv", index=False)
    for name, s in (("偽彩色對應的測試 EO", D[D.pseudo]), ("其他測試 EO", D[~D.pseudo])):
        print(f"{name}（{len(s)}）：內點比例 中位數 {s.inlier_ratio.median():.2f}；>0.3 佔 {np.mean(s.inlier_ratio > .3):.2f}；"
              f">0.5 佔 {np.mean(s.inlier_ratio > .5):.2f}；縮圖相關中位數 {s.thumb_sim.median():.2f}")


if __name__ == "__main__":
    main()
