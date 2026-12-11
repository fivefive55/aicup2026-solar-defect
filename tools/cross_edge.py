"""12/02（Grok、Fable 建議）：亮區是否跨模組邊框。每張偽彩色照色表反推 → 整張取第 97 百分位門檻的連通區 →
對每片模組：與模組相交的最大亮區，有多少比例落在模組外（out_frac），以及這個亮區碰到幾片其他模組（n_mod）。
只算考卷各層＋隨機 2000 片對照。  python tools/cross_edge.py
"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np, pandas as pd
from scipy.stats import spearmanr
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
TE = PROJ / "data/9_30_test_set"


def job(args):
    from palette_pick import pick_palette
    from pseudo_stress import lut_of
    key, allpts, want = args
    rgb = cv2.imdecode(np.fromfile(str(TE / key), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].copy()
    lut = lut_of(pick_palette(rgb)).astype(np.int32)
    flat = rgb.reshape(-1, 3).astype(np.int32)
    code = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    uc, inv = np.unique(code, return_inverse=True)
    cols = np.stack([(uc >> 16) & 255, (uc >> 8) & 255, uc & 255], 1)
    g = ((cols[:, None, :] - lut[None]) ** 2).sum(-1).argmin(1).astype(np.float32)[inv].reshape(rgb.shape[:2])
    H, W = g.shape
    lab_mod = np.zeros((H, W), np.int32)
    for j, pts in enumerate(allpts):
        cv2.fillPoly(lab_mod, [np.round(np.array(pts)).astype(np.int32)], j + 1)
    inmod = lab_mod > 0
    thr = np.percentile(g[inmod], 97) if inmod.sum() > 100 else 255
    n, cc = cv2.connectedComponents((cv2.GaussianBlur(g, (3, 3), 0) >= thr).astype(np.uint8))
    out = []
    for i in want:
        m = lab_mod == i + 1
        ids, cnt = np.unique(cc[m], return_counts=True); keep = ids > 0
        if not keep.any():
            out.append((key, i, 0.0, 0, 0.0)); continue
        c = ids[keep][np.argmax(cnt[keep])]
        comp = cc == c
        tot = comp.sum(); outside = (comp & ~m).sum()
        others = len(set(np.unique(lab_mod[comp & ~m])) - {0, i + 1})
        out.append((key, i, float(outside / tot), others, float((comp & m).sum() / m.sum())))
    return out


if __name__ == "__main__":
    from pc_trackq_exam import exams
    E = exams()
    v25 = json.loads((PROJ / "submissions/solar_v25_topk4.json").read_text(encoding="utf-8"))
    pc = set(pd.read_csv(PROJ / "results/pc2_track.csv").key)
    want = set().union(*[L for L, _ in E.values()])
    rng = np.random.default_rng(0)
    allm = [(k, i) for k in pc for i in range(len(v25[k]))]
    want |= set(map(tuple, [allm[j] for j in rng.choice(len(allm), 2000, replace=False)]))
    by = {}
    for k, i in want:
        if k in pc: by.setdefault(k, []).append(int(i))
    jobs = [(k, [o["points"] for o in v25[k]], v) for k, v in by.items()]
    with Pool(12) as p:
        rows = [r for rr in p.map(job, jobs, chunksize=2) for r in rr]
    M = pd.DataFrame(rows, columns=["key", "idx", "out_frac", "n_mod", "in_frac"])
    M.to_csv(PROJ / "results/cross_edge.csv", index=False)
    keys = list(zip(M.key, M.idx)); res = []
    for c in ["out_frac", "n_mod", "in_frac"]:
        mp = {}
        for n, (L, h) in E.items():
            s = M[np.array([t in L for t in keys])][c]; mp[n] = s.mean()
        res.append((c, round(spearmanr(list(mp.values()), [h for _, h in E.values()]).correlation, 2), *[round(mp[n], 3) for n in E], round(M[c].mean(), 3)))
    print(pd.DataFrame(res, columns=["量", "Spearman", *[f"{n}({h})" for n, (_, h) in E.items()], "全體"]).to_string(index=False))
    for n, (L, h) in E.items():
        s = M[np.array([t in L for t in keys])]
        print(n, h, "亮區跨到 ≥2 片其他模組的比例", round(float((s.n_mod >= 2).mean()), 2))
