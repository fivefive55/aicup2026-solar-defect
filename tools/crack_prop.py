"""12/01 Fable：裂紋場景外推。已知熱點模組（測試：裂紋對位收的片）用 IR→IR 影像對位（ORB＋RANSAC 單應）
傳到同場景其他影格，落點最近模組 < --near、第二近 > --second 才收。
  訓練驗證：python tools/crack_prop.py --train G04
  測試：    python tools/crack_prop.py --src submissions/solar_v87_crackadd.json [--out 新檔 --add]
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--train", default="", help="訓練組（逗號分隔）做驗證")
ap.add_argument("--src")
ap.add_argument("--out")
ap.add_argument("--add", action="store_true")
ap.add_argument("--near", type=float, default=0.4)
ap.add_argument("--second", type=float, default=0.6)
ap.add_argument("--min-inl", type=int, default=40)
ap.add_argument("--min-ratio", type=float, default=0.3)
a = ap.parse_args()

orb = cv2.ORB_create(1500)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def feats(p):
    g = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    kp, des = orb.detectAndCompute(g, None)
    return np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32), des, g.shape


def homog(fa, fb):
    pa, da, _ = fa
    pb, db, _ = fb
    if da is None or db is None or len(da) < 20 or len(db) < 20:
        return None
    m = [x[0] for x in bf.knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(m) < a.min_inl:
        return None
    H, inl = cv2.findHomography(pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]], cv2.RANSAC, 4.0)
    if H is None or inl.sum() < a.min_inl or inl.mean() < a.min_ratio:
        return None
    return H


def cen(pts):
    return np.array(pts, float).mean(0)


def area(pts):
    return abs(cv2.contourArea(np.array(pts, np.float32)))


def pick(H, c, mods, shape):
    p = cv2.perspectiveTransform(np.float32([[c]]), H)[0, 0]
    if not (0 <= p[0] < shape[1] and 0 <= p[1] < shape[0]):
        return None
    mc = np.array([cen(m) for m in mods])
    unit = float(np.sqrt(np.median([area(m) for m in mods])))
    dd = np.linalg.norm(mc - p, axis=1) / unit
    o = np.argsort(dd)
    if dd[o[0]] < a.near and (len(o) < 2 or dd[o[1]] > a.second):
        return int(o[0])
    return None


if a.train:
    root = PROJ / "data/9_16_train_set/train"
    G = set(a.train.split(","))
    fr = [r["frame_id"] for r in csv.DictReader(open(PROJ / "data/folds.csv", encoding="utf-8")) if r["group"] in G]
    L, F = {}, {}
    for f in fr:
        ir = json.loads((root / "IR/label" / f"{f}.json").read_text(encoding="utf-8"))
        L[f] = [(s["points"], s["label"]) for s in ir["shapes"] if s["label"] in ("solar_panel", "hotspot")]
        F[f] = feats(root / "IR/image" / f"{f}.jpg")
    R = []
    for s in fr:
        hs = [cen(p) for p, l in L[s] if l == "hotspot"]
        if not hs:
            continue
        for t in fr:
            if t == s or not L[t]:
                continue
            H = homog(F[s], F[t])
            if H is None:
                continue
            mods = [p for p, _ in L[t]]
            for c in hs:
                j = pick(H, c, mods, F[t][2])
                if j is not None:
                    R.append((s, t, j, L[t][j][1] == "hotspot"))
    R = pd.DataFrame(R, columns=["s", "t", "j", "hit"])
    R.to_csv(PROJ / "results/crack_prop_train.csv", index=False)
    u = R.drop_duplicates(["t", "j"])
    tot = sum(l == "hotspot" for v in L.values() for _, l in v)
    print(f"訓練 {sorted(G)} {len(fr)} 影格：傳播 {len(R)} 次、去重 {len(u)} 片，命中 {u.hit.mean():.3f}；"
          f"覆蓋熱點 {int(u.hit.sum())}/{tot}；有傳播的目標影格 {u.t.nunique()}")
    raise SystemExit

d = json.loads(Path(a.src).read_text(encoding="utf-8"))
gray = sorted(set(pd.read_csv(PROJ / "results/dsup_gray_test.csv").key))
cm = pd.read_csv(PROJ / "results/crack_map_test.csv")
acc = cm[cm.inside & (cm.near < 0.4) & (cm.second > 0.6)].drop_duplicates(["key", "idx"])
srcs = list(zip(acc.key, acc.idx))
test = PROJ / "data/9_30_test_set"
F = {k: feats(test / k) for k in gray}
known = set(srcs)
R = []
for s, i in srcs:
    c = cen(d[s][i]["points"])
    for t in gray:
        if t == s or not d.get(t):
            continue
        H = homog(F[s], F[t])
        if H is None:
            continue
        j = pick(H, c, [o["points"] for o in d[t]], F[t][2])
        if j is not None:
            R.append((s, i, t, j, d[t][j]["label"], (t, j) in known))
R = pd.DataFrame(R, columns=["s", "i", "t", "j", "label", "known"])
R.to_csv(PROJ / "results/crack_prop_test.csv", index=False)
new = R[~R.known].drop_duplicates(["t", "j"])
print(f"測試：來源 {len(srcs)} 片；傳播 {len(R)} 次；落到已知片 {int(R.known.sum())}；新片 {len(new)}（{new.t.nunique()} 張），"
      f"其中已是 hotspot {int((new.label == 'hotspot').sum())}、panel {int((new.label == 'solar_panel').sum())}")
if a.out:
    hot = next(o for v in d.values() for o in v if o["label"] == "hotspot")
    n_add = 0
    if a.add:
        for t, j in zip(new.t, new.j):
            o = d[t][j]
            if o["label"] == "solar_panel":
                o["label"] = "hotspot"; o["reason"] = hot["reason"]; n_add += 1
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"改標 {n_add} → {a.out}")
