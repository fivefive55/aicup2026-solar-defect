"""12/02 下午（Fable 建議）：同張中位模組模板相減。每張偽彩色照色表反推 → 模組拉正 32x64（四種翻轉取跟模板最像的）→
逐像素中位模板 → 殘差最大值 z、殘差 p95、殘差正面積。用考卷（pc_trackq_exam）看能不能分層。
  python tools/track_tpl.py   → results/track_tpl_mod.csv
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np, pandas as pd
from scipy.stats import spearmanr
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from track_loc import rect, TE  # noqa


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
    g = ((cols[:, None, :] - lut[None]) ** 2).sum(-1).argmin(1).astype(np.float32)[inv].reshape(rgb.shape[:2])
    C, ids = [], []
    for i, pts in items:
        try:
            c = rect(g, pts)[2:-2, 2:-2]; c = c - np.median(c); C.append(c); ids.append(i)
        except Exception:
            pass
    if len(C) < 5:
        return []
    C = np.stack(C)
    tpl = np.median(C, 0)
    out = []
    for i, c in zip(ids, C):
        best = min((c[::a, ::b] for a in (1, -1) for b in (1, -1)), key=lambda x: np.abs(x - tpl).mean())
        r = cv2.GaussianBlur(best - tpl, (5, 5), 1.5)
        out.append((key, i, float(r.max()), float(np.percentile(r, 95)), float((r > 10).mean())))
    sc = np.array([o[2] for o in out]); med = np.median(sc); mad = np.median(np.abs(sc - med)) + 1
    return [(*o, float((o[2] - med) / mad)) for o in out]


if __name__ == "__main__":
    v25 = json.loads((PROJ / "submissions/solar_v25_topk4.json").read_text(encoding="utf-8"))
    T = pd.read_csv(PROJ / "results/pc2_track.csv")
    jobs = [(k, [(int(i), v25[k][int(i)]["points"]) for i in g.idx]) for k, g in T.groupby("key")]
    with Pool(12) as p:
        rows = [r for rr in p.map(job, jobs, chunksize=2) for r in rr]
    M = pd.DataFrame(rows, columns=["key", "idx", "rmax", "rp95", "rarea", "rz"]).merge(T, on=["key", "idx"])
    M.to_csv(PROJ / "results/track_tpl_mod.csv", index=False)
    for c in ["rmax", "rp95", "rarea", "rz"]:
        M[c + "_t"] = M.groupby("track")[c].transform("median")
    from pc_trackq_exam import exams
    E = exams(); keys = list(zip(M.key, M.idx)); res = []
    for c in ["rmax", "rp95", "rarea", "rz", "rmax_t", "rp95_t", "rarea_t", "rz_t"]:
        r = M[c].rank(pct=True); mp = {n: r[np.array([t in L for t in keys])].mean() for n, (L, h) in E.items()}
        res.append((c, round(spearmanr(list(mp.values()), [h for _, h in E.values()]).correlation, 2), *[round(mp[n], 3) for n in E]))
    print(pd.DataFrame(res, columns=["量", "Spearman", *[f"{n}({h})" for n, (_, h) in E.items()]]).to_string(index=False))
