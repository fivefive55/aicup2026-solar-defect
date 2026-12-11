"""12/02：灰階測試「場景 × 實體模組軌跡」嚴格版（Fable gg_scene 為起點）。
每個場景選基準影格（模組數＝眾數裡最前面那張），其他影格各自 SIFT＋RANSAC 直接對位到基準；
|縮放−1| < --max-scale-dev、內點 ≥ --min-inl 才收。模組中心映到基準後用 Hungarian 一對一配對（距離 < --max-dist 模組邊長）。
對不上的影格另成場景（遞迴：剩下的再選基準）。輸出：
  results/st_track.csv：key, idx, scene, track(=scene:ref_idx), dist
  results/st_scene.csv：scene, ref, n_frames, n_mod_ref, matched_frac
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--min-inl", type=int, default=60)
ap.add_argument("--max-scale-dev", type=float, default=0.15)
ap.add_argument("--max-dist", type=float, default=0.35)
ap.add_argument("--min-scene", type=int, default=4)
ap.add_argument("--sub", default="submissions/solar_v98_v97ins.json")
a = ap.parse_args()

d = json.loads((PROJ / a.sub).read_text(encoding="utf-8"))
S = pd.read_csv(PROJ / "results/fable_1202/gg_scene.csv")
sift = cv2.SIFT_create(3000)
bf = cv2.BFMatcher(cv2.NORM_L2)
FE = {}


def fe(k):
    if k not in FE:
        g = cv2.imdecode(np.fromfile(str(PROJ / "data/9_30_test_set" / k), np.uint8), cv2.IMREAD_GRAYSCALE)
        g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
        kp, des = sift.detectAndCompute(g, None)
        FE[k] = (np.float32([p.pt for p in kp]), des)
    return FE[k]


def homog(k, r):
    pa, da = fe(k)
    pb, db = fe(r)
    if da is None or db is None or len(da) < 20 or len(db) < 20:
        return None, 0
    m = [x[0] for x in bf.knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(m) < a.min_inl:
        return None, len(m)
    H, inl = cv2.findHomography(pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]], cv2.RANSAC, 3.0)
    if H is None or inl.sum() < a.min_inl:
        return None, int(inl.sum()) if inl is not None else 0
    sc = np.sqrt(abs(np.linalg.det(H[:2, :2])))
    if abs(sc - 1) > a.max_scale_dev:
        return None, int(inl.sum())
    return H, int(inl.sum())


cen = lambda p: np.array(p, float).mean(0)
area = lambda p: abs(cv2.contourArea(np.array(p, np.float32)))

rows, srows = [], []
sid = 0
for _, grp in S[S["size"] >= a.min_scene].groupby("scene"):
    pool = list(grp.key)
    while len(pool) >= a.min_scene:
        nm = pd.Series({k: len(d[k]) for k in pool})
        ref = nm[nm == nm.mode().iloc[0]].index[0]
        rc = np.array([cen(o["points"]) for o in d[ref]])
        unit = float(np.sqrt(np.median([area(o["points"]) for o in d[ref]])))
        members, left, fr_match = [ref], [], []
        for i in range(len(d[ref])):
            rows.append((ref, i, sid, f"{sid}:{i}", 0.0))
        for k in pool:
            if k == ref:
                continue
            H, n = homog(k, ref)
            if H is None:
                left.append(k); continue
            kc = np.array([cen(o["points"]) for o in d[k]])
            mp = cv2.perspectiveTransform(kc[None].astype(np.float32), H)[0]
            C = np.linalg.norm(mp[:, None] - rc[None], axis=2) / unit
            ri, ci = linear_sum_assignment(C)
            ok = C[ri, ci] < a.max_dist
            fr_match.append(ok.sum() / max(len(kc), 1))
            members.append(k)
            for i, j, c in zip(ri[ok], ci[ok], C[ri, ci][ok]):
                rows.append((k, int(i), sid, f"{sid}:{int(j)}", float(c)))
        if len(members) >= a.min_scene:
            srows.append((sid, ref, len(members), len(d[ref]), float(np.mean(fr_match)) if fr_match else 1.0))
            sid += 1
        else:
            rows = [r for r in rows if r[2] != sid]
        pool = left if len(left) < len(pool) - 1 else []
    FE.clear()

T = pd.DataFrame(rows, columns=["key", "idx", "scene", "track", "dist"])
SC = pd.DataFrame(srows, columns=["scene", "ref", "n_frames", "n_mod_ref", "matched_frac"])
T.to_csv(PROJ / "results/st_track.csv", index=False)
SC.to_csv(PROJ / "results/st_scene.csv", index=False)
print(SC.sort_values("n_frames", ascending=False).head(15).to_string())
print("影格", T.key.nunique(), "軌跡", T.track.nunique(), "配對距離中位", round(T.dist[T.dist > 0].median(), 3))
