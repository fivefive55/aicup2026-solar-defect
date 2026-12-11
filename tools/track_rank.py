"""12/02 晚：軌跡層級熱點排序。每片模組拉正成 32x64，算幾個像素特徵，換成「同一影格內的 z 分數」，
再對整條軌跡取中位數。先在訓練 G02–G04（GT 軌跡）看哪個特徵把熱點軌跡排第一，再套到測試軌跡。
  python tools/track_rank.py
輸出 results/track_rank_train.csv、results/track_rank_test.csv
"""
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
TR = PROJ / "data/9_16_train_set/train/IR"
TE = PROJ / "data/9_30_test_set"
FEATS = ["mean", "spot", "spotk", "frac", "hotcell", "grad"]


def rect(img, pts):
    pts = np.array(pts, np.float32)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
    # 讓長邊在水平方向
    e = np.linalg.norm(pts[1] - pts[0]); f = np.linalg.norm(pts[2] - pts[1])
    W, H = (64, 32) if e >= f else (32, 64)
    M = cv2.getPerspectiveTransform(pts, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    c = cv2.warpPerspective(img, M, (W, H)).astype(np.float32)
    return c if W == 64 else c.T


def modfeat(c):
    c = c[3:-3, 3:-3]
    med = np.median(c); p99 = np.percentile(c, 99); p50 = med
    sm = cv2.GaussianBlur(c, (5, 5), 1.5)
    spot = float(sm.max() - p50)
    spotk = float(np.sort(sm.ravel())[-15:].mean() - p50)  # 局部小熱斑
    thr = p50 + 0.5 * (p99 - p50 + 1e-3)
    frac = float((c > thr).mean())  # 熱的面積比例（小＝局部熱斑）
    # 分成 2x6 塊電池區，最熱塊 − 其他塊中位
    h, w = c.shape
    cells = [c[i * h // 2:(i + 1) * h // 2, j * w // 6:(j + 1) * w // 6].mean() for i in range(2) for j in range(6)]
    hotcell = float(max(cells) - np.median(cells))
    grad = float(np.abs(cv2.Laplacian(sm, cv2.CV_32F)).max())
    return [float(c.mean()), spot, spotk, frac, hotcell, grad]


def frame_job(args):
    path, items = args  # items: [(idx, pts)]
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    out = []
    for i, pts in items:
        try:
            out.append((i, modfeat(rect(img, pts))))
        except Exception:
            out.append((i, [np.nan] * len(FEATS)))
    return out


def zframe(df):
    for f in FEATS:
        g = df.groupby("key")[f]
        med = g.transform("median"); mad = g.transform(lambda x: (x - x.median()).abs().median()) + 1e-3
        df[f + "_z"] = (df[f] - med) / mad
        df[f + "_r"] = g.rank(pct=True)
    return df


def agg(df):
    cols = {f + "_z": "median" for f in FEATS} | {f + "_r": "median" for f in FEATS}
    A = df.groupby("track").agg(cols)
    A["L"] = df.groupby("track").size()
    for f in FEATS:  # 這條軌跡在幾成影格是該影格第一
        df["_top"] = df.groupby("key")[f].rank(ascending=False) == 1
        A[f + "_top1"] = df.groupby("track")["_top"].mean()
    return A


if __name__ == "__main__":
    # 訓練
    T = pd.read_csv(PROJ / "results/train_tracks_G02_G03_G04.csv")
    jobs = []
    for fr, g in T.groupby("frame"):
        lab = json.loads((TR / "label" / f"{fr}.json").read_text(encoding="utf-8"))
        sh = [s for s in lab["shapes"] if s["label"] in ("solar_panel", "hotspot")]
        jobs.append((TR / "image" / f"{fr}.jpg", [(int(i), sh[int(i)]["points"]) for i in g.idx]))
    with Pool(12) as p:
        R = p.map(frame_job, jobs, chunksize=4)
    feat = {(str(j[0].stem), i): v for j, r in zip(jobs, R) for i, v in r}
    T["key"] = T.frame
    for k, f in enumerate(FEATS):
        T[f] = [feat[(str(a), int(b))][k] for a, b in zip(T.frame, T.idx)]
    T = zframe(T)
    A = agg(T)
    A["hot"] = T.assign(h=T.label == "hotspot").groupby("track").h.mean()
    A["grp"] = T.groupby("track").grp.first()
    A.to_csv(PROJ / "results/track_rank_train.csv")
    print("== 訓練：L≥5 軌跡裡，熱點軌跡（hot≥0.3）在各特徵的名次 ==")
    B = A[A.L >= 5]
    for gname, b in B.groupby("grp"):
        hot = b[b.hot >= 0.3].index
        line = []
        for c in [f + s for f in FEATS for s in ("_z", "_top1")]:
            rk = b[c].rank(ascending=False)
            line.append(f"{c}:{','.join(str(int(rk[h])) for h in hot)}")
        print(f"{gname}（{len(b)} 條，熱點 {len(hot)} 條）", " ".join(line))
    # 測試
    d = json.loads((PROJ / "submissions/solar_v98_v97ins.json").read_text(encoding="utf-8"))
    S = pd.read_csv(PROJ / "results/gg2_track.csv")
    jobs = [(TE / k, [(int(i), d[k][int(i)]["points"]) for i in g.idx]) for k, g in S.groupby("key")]
    with Pool(12) as p:
        R = p.map(frame_job, jobs, chunksize=4)
    feat = {}
    for (path, items), r in zip(jobs, R):
        k = path.relative_to(TE).as_posix()
        for i, v in r:
            feat[(k, i)] = v
    for k, f in enumerate(FEATS):
        S[f] = [feat[(a, int(b))][k] for a, b in zip(S.key, S.idx)]
    S = zframe(S)
    A2 = agg(S)
    A2.to_csv(PROJ / "results/track_rank_test.csv")
    print("測試軌跡", len(A2), "（L≥10：", int((A2.L >= 10).sum()), "）")
