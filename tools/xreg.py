"""12/02：測試灰階 IR 影格和其他影像（測試偽彩色 IR／訓練 IR）有沒有拍到同一批模組。
ORB（轉灰階＋CLAHE）＋knn 0.75＋RANSAC 單應；內點 ≥--min-inl 且比例 ≥--min-ratio 算對上。多程序。
  python tools/xreg.py --target pc      # 灰階 × 測試偽彩色
  python tools/xreg.py --target train   # 灰階 × 訓練 IR
  python tools/xreg.py --target gray    # 灰階 × 灰階（只算 o > g 的一半）
輸出 results/xreg_<target>.csv：gray_key, other, inl, ratio, H（9 個數）
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
TEST = PROJ / "data/9_30_test_set"
TRAIN = PROJ / "data/9_16_train_set/train/IR/image"
F = {}


def feats(p):
    g = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    kp, des = cv2.ORB_create(1500).detectAndCompute(g, None)
    return (np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)), des


def init(items):
    global F, BF
    BF = cv2.BFMatcher(cv2.NORM_HAMMING)
    for k, p in items:
        F[k] = feats(p)


def job(args):
    g, others, min_inl, min_ratio = args
    pa, da = F[g]
    out = []
    if da is None or len(da) < 20:
        return out
    for o in others:
        pb, db = F[o]
        if db is None or len(db) < 20:
            continue
        m = [x[0] for x in BF.knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        if len(m) < min_inl:
            continue
        H, inl = cv2.findHomography(pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]], cv2.RANSAC, 4.0)
        if H is None or inl.sum() < min_inl or inl.mean() < min_ratio:
            continue
        out.append((g, o, int(inl.sum()), float(inl.mean()), *H.ravel().tolist()))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["pc", "train", "gray", "pcself"], required=True)
    ap.add_argument("--min-inl", type=int, default=40)
    ap.add_argument("--min-ratio", type=float, default=0.3)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    gray = sorted(set(pd.read_csv(PROJ / "results/dsup_gray_test.csv").key))
    if a.target == "pcself":  # 12/02 晚：偽彩色 × 偽彩色（只算 o > g）
        d0 = json.loads((PROJ / "submissions/solar_v98_v97ins.json").read_text(encoding="utf-8"))
        gray = sorted(k for k in d0 if "/IR/" in k and k not in set(gray))
    items = [(k, TEST / k) for k in gray]
    if a.target == "pc":
        d = json.loads((PROJ / "submissions/solar_v98_v97ins.json").read_text(encoding="utf-8"))
        others = sorted(k for k in d if "/IR/" in k and k not in set(gray))
        items += [(k, TEST / k) for k in others]
    elif a.target in ("gray", "pcself"):
        others = gray
    else:
        fr = [r["frame_id"] for r in csv.DictReader(open(PROJ / "data/folds.csv", encoding="utf-8"))]
        others = [f"train:{f}" for f in fr]
        items += [(f"train:{f}", TRAIN / f"{f}.jpg") for f in fr]
    print(f"灰階 {len(gray)} × {a.target} {len(others)}", flush=True)
    with Pool(a.procs, initializer=init, initargs=(items,)) as pool:
        R = [r for res in pool.imap_unordered(job, [(g, [o for o in others if a.target not in ("gray", "pcself") or o > g], a.min_inl, a.min_ratio) for g in gray], chunksize=4) for r in res]
    cols = ["gray_key", "other", "inl", "ratio"] + [f"h{i}" for i in range(9)]
    R = pd.DataFrame(R, columns=cols)
    R.to_csv(PROJ / f"results/xreg_{a.target}.csv", index=False)
    print(f"對上 {len(R)} 組；灰階影格有對上的 {R.gray_key.nunique()}；對方影格 {R.other.nunique()}")
    if len(R):
        print(R.inl.describe().round(1).to_dict())
