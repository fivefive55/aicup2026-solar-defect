"""12/02 下午：反光 vs 真熱斑（文獻：反光隨視角在模組上移動或消失，真熱斑固定在模組同一位置、每張都在）。
偽彩色照色表反推溫度順序 → 每片模組拉正 32x64 → 最熱點 z 與位置（對折成離中心距離，抵消 180 度翻轉）。
軌跡層級：loc_sd（強熱點影格的位置離散）、persist（熱點 z 夠強的影格比例）、zmed（z 中位）。
用 pc_trackq 的考卷（Public 量過命中率的 6 層）看這些量能不能分開高低命中層。
  python tools/track_loc.py
輸出 results/track_loc_mod.csv（每片）、results/track_loc_track.csv（每條軌跡）
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
TE = PROJ / "data/9_30_test_set"
R = PROJ / "results"


def rect(img, pts):
    pts = np.array(pts, np.float32)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
    e = np.linalg.norm(pts[1] - pts[0]); f = np.linalg.norm(pts[2] - pts[1])
    W, H = (64, 32) if e >= f else (32, 64)
    M = cv2.getPerspectiveTransform(pts, np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    c = cv2.warpPerspective(img, M, (W, H)).astype(np.float32)
    return c if W == 64 else c.T


def job(args):
    from palette_pick import pick_palette
    from pseudo_stress import lut_of
    key, items = args
    rgb = cv2.imdecode(np.fromfile(str(TE / key), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()
    lut = lut_of(pick_palette(rgb)).astype(np.int32)
    flat = rgb.reshape(-1, 3).astype(np.int32)
    code = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    uc, inv = np.unique(code, return_inverse=True)
    cols = np.stack([(uc >> 16) & 255, (uc >> 8) & 255, uc & 255], 1)
    idx = ((cols[:, None, :] - lut[None]) ** 2).sum(-1).argmin(1).astype(np.float32)
    g = idx[inv].reshape(rgb.shape[:2])
    out = []
    for i, pts in items:
        try:
            c = rect(g, pts)[3:-3, 3:-3]
            sm = cv2.GaussianBlur(c, (5, 5), 1.5)
            med = np.median(c); mad = np.median(np.abs(c - med)) + 1.0
            yy, xx = np.unravel_index(np.argmax(sm), sm.shape)
            fx = abs(xx / (sm.shape[1] - 1) - 0.5); fy = abs(yy / (sm.shape[0] - 1) - 0.5)
            out.append((key, i, float((sm.max() - med) / mad), fx, fy, float(med)))
        except Exception:
            out.append((key, i, np.nan, np.nan, np.nan, np.nan))
    return out


def main():
    v25 = json.loads((PROJ / "submissions/solar_v25_topk4.json").read_text(encoding="utf-8"))
    T = pd.read_csv(R / "pc2_track.csv")
    jobs = [(k, [(int(i), v25[k][int(i)]["points"]) for i in g.idx]) for k, g in T.groupby("key")]
    with Pool(12) as p:
        rows = [r for rr in p.map(job, jobs, chunksize=2) for r in rr]
    M = pd.DataFrame(rows, columns=["key", "idx", "z", "fx", "fy", "med"]).merge(T, on=["key", "idx"])
    # 影格內 z 名次（排除整張亮度差）
    M["zr"] = M.groupby("key").z.rank(pct=True)
    M.to_csv(R / "track_loc_mod.csv", index=False)
    thr = M.z.quantile(0.9)
    rows = []
    for t, g in M.groupby("track"):
        s = g[g.z >= thr]
        sd = float(np.hypot(s.fx.std(), s.fy.std())) if len(s) >= 2 else np.nan
        rows.append((t, len(g), sd, float((g.z >= thr).mean()), float(g.z.median()), float(g.zr.median())))
    A = pd.DataFrame(rows, columns=["track", "n", "loc_sd", "persist", "zmed", "zrmed"]).set_index("track")
    A.to_csv(R / "track_loc_track.csv")
    M = M.join(A, on="track")
    M["loc_sd_neg"] = -M.loc_sd

    # 考卷
    from pc_trackq_exam import exams
    E = exams()
    U = M[M.tlen >= 3].copy()
    keys = list(zip(U.key, U.idx))
    print(f"z 第 90 百分位 {thr:.2f}；≥3 張軌跡上的模組 {len(U)}")
    res = []
    for c in ["z", "zr", "zmed", "zrmed", "persist", "loc_sd_neg"]:
        r = U[c].rank(pct=True)
        mp, nn = {}, {}
        for n, (L, h) in E.items():
            m = np.array([t in L for t in keys])
            mp[n] = r[m].mean(); nn[n] = int(m.sum())
        rho = spearmanr([mp[n] for n in E], [h for _, h in E.values()]).correlation
        res.append((c, round(rho, 2), *[round(mp[n], 3) for n in E]))
    print("各層在 ≥3 張軌跡上的片數：", nn)
    print(pd.DataFrame(res, columns=["量", "Spearman", *[f"{n}({h})" for n, (_, h) in E.items()]]).to_string(index=False))


if __name__ == "__main__":
    main()
