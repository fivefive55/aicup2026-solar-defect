"""12/02：在訓練組上驗證「ORB 配對 → 對齊篩選 → union-find 軌跡」：熱點軌跡純度和長度。
  python tools/train_tracks_check.py --groups G02,G04
"""
import argparse, csv, json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import cv2, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
PROJ = Path(__file__).resolve().parent.parent
ROOT = PROJ / "data/9_16_train_set/train/IR"
F = {}
def feats(f):
    g = cv2.imdecode(np.fromfile(str(ROOT / "image" / f"{f}.jpg"), np.uint8), cv2.IMREAD_GRAYSCALE)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    kp, des = cv2.ORB_create(1500).detectAndCompute(g, None)
    return (np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)), des
def init(fr):
    global F, BF
    BF = cv2.BFMatcher(cv2.NORM_HAMMING)
    for f in fr: F[f] = feats(f)
def job(args):
    g, others = args; pa, da = F[g]; out = []
    if da is None or len(da) < 20: return out
    for o in others:
        pb, db = F[o]
        if db is None or len(db) < 20: continue
        m = [x[0] for x in BF.knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        if len(m) < 40: continue
        H, inl = cv2.findHomography(pa[[x.queryIdx for x in m]], pb[[x.trainIdx for x in m]], cv2.RANSAC, 4.0)
        if H is None or inl.sum() < 40 or inl.mean() < 0.3: continue
        out.append((g, o, int(inl.sum()), H))
    return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--groups", default="G02,G04"); a = ap.parse_args()
    G = set(a.groups.split(","))
    fr = [r["frame_id"] for r in csv.DictReader(open(PROJ / "data/folds.csv", encoding="utf-8")) if r["group"] in G]
    grp = {r["frame_id"]: r["group"] for r in csv.DictReader(open(PROJ / "data/folds.csv", encoding="utf-8"))}
    L = {}
    for f in fr:
        ir = json.loads((ROOT / "label" / f"{f}.json").read_text(encoding="utf-8"))
        L[f] = [(np.array(s["points"], float), s["label"]) for s in ir["shapes"] if s["label"] in ("solar_panel", "hotspot")]
    fr = [f for f in fr if L[f]]
    with Pool(12, initializer=init, initargs=(fr,)) as pool:
        R = [r for res in pool.imap_unordered(job, [(g, [o for o in fr if o > g and grp[o] == grp[g]]) for g in fr], chunksize=4) for r in res]
    cen = lambda p: p.mean(0); area = lambda p: abs(cv2.contourArea(p.astype(np.float32)))
    C = {f: np.array([cen(p) for p, _ in L[f]]) for f in fr}; U = {f: np.sqrt(np.median([area(p) for p, _ in L[f]])) for f in fr}
    links = []
    for g, o, inl, H in R:
        sc = np.sqrt(abs(np.linalg.det(H[:2, :2])))
        if not 0.8 <= sc <= 1.25: continue
        mp = cv2.perspectiveTransform(C[g][None].astype(np.float32), H)[0]
        ins = (mp[:, 0] >= 0) & (mp[:, 0] < 640) & (mp[:, 1] >= 0) & (mp[:, 1] < 512)
        if ins.sum() < 2: continue
        D = np.linalg.norm(mp[:, None] - C[o][None], axis=2) / U[o]; D[~ins] = 9
        ri, ci = linear_sum_assignment(D); ok = D[ri, ci] < 0.3
        if ok.sum() / ins.sum() >= 0.7: links.append((inl, g, o, list(zip(ri[ok], ci[ok]))))
    parent = {}; members = {}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for f in fr:
        for i in range(len(L[f])): n = (f, i); parent[n] = n; members[n] = {n}
    for _, g, o, mm in sorted(links, key=lambda t: -t[0]):
        if any(find((g, i)) != find((o, j)) and {k for k, _ in members[find((g, i))]} & {k for k, _ in members[find((o, j))]} for i, j in mm): continue
        for i, j in mm:
            ra, rb = find((g, i)), find((o, j))
            if ra == rb or {k for k, _ in members[ra]} & {k for k, _ in members[rb]}: continue
            parent[rb] = ra; members[ra] |= members.pop(rb)
    dump = [(f, i, f"{r[0]}#{r[1]}", grp[r[0]], L[f][i][1]) for r, ms in members.items() for f, i in ms]
    pd.DataFrame(dump, columns=["frame", "idx", "track", "grp", "label"]).to_csv(PROJ / f"results/train_tracks_{'_'.join(sorted(G))}.csv", index=False)
    rows = []
    for r, ms in members.items():
        labs = [L[f][i][1] == "hotspot" for f, i in ms]
        rows.append((grp[r[0]], len(ms), sum(labs)))
    T = pd.DataFrame(rows, columns=["grp", "n", "hot"])
    print(f"訓練 {sorted(G)} {len(fr)} 影格：配對 {len(R)}、採用連結 {len(links)}")
    for gname, t in T.groupby("grp"):
        h = t[t.hot > 0]
        print(f"{gname}: 軌跡 {len(t)}（≥5 張 {int((t.n>=5).sum())}）；含熱點的軌跡 {len(h)}，熱點總數 {int(t.hot.sum())}；"
              f"含熱點軌跡的純度（熱點/長度）中位 {np.median(h.hot/h.n):.3f}、加權 {h.hot.sum()/h.n.sum():.3f}；長度中位 {h.n.median()}；"
              f"熱點落在純度≥0.8 軌跡的比例 {h[h.hot/h.n>=0.8].hot.sum()/max(h.hot.sum(),1):.3f}")
        print("   含熱點軌跡（長度, 熱點數）前 15：", sorted(zip(h.n, h.hot), reverse=True)[:15])
