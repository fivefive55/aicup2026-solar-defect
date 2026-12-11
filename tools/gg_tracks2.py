"""12/02：用 xreg_gray.csv（ORB 灰階×灰階）建實體模組軌跡。
每組配對：縮放 0.8–1.25、模組對齊率（映過去後 Hungarian 一對一、距離 <0.3 模組邊長的比例）≥ --min-align 才收。
連結按內點數由大到小加入 union-find；會讓同一條軌跡在同一張影格出現兩片的連結整組丟掉。
輸出 results/gg2_track.csv（key, idx, track, tlen）、results/gg2_pairs.csv。
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--min-align", type=float, default=0.7)
ap.add_argument("--max-dist", type=float, default=0.3)
ap.add_argument("--pairs", default="results/xreg_gray.csv")
ap.add_argument("--sub", default="submissions/solar_v98_v97ins.json")
ap.add_argument("--tag", default="gg2", help="輸出 results/<tag>_track.csv、<tag>_pairs.csv（偽彩色用 pc2）")
a = ap.parse_args()

d = json.loads((PROJ / a.sub).read_text(encoding="utf-8"))
R = pd.read_csv(PROJ / a.pairs).sort_values("inl", ascending=False)
cen = lambda p: np.array(p, float).mean(0)
area = lambda p: abs(cv2.contourArea(np.array(p, np.float32)))
C = {k: np.array([cen(o["points"]) for o in d[k]]) for k in set(R.gray_key) | set(R.other) if d.get(k)}
U = {k: float(np.sqrt(np.median([area(o["points"]) for o in d[k]]))) for k in C}

pairs, links = [], []
for _, r in R.iterrows():
    g, o = r.gray_key, r.other
    if g not in C or o not in C:
        continue
    H = r[[f"h{i}" for i in range(9)]].values.astype(float).reshape(3, 3)
    sc = np.sqrt(abs(np.linalg.det(H[:2, :2])))
    if not 0.8 <= sc <= 1.25:
        pairs.append((g, o, r.inl, sc, 0, 0)); continue
    mp = cv2.perspectiveTransform(C[g][None].astype(np.float32), H)[0]
    ins = (mp[:, 0] >= 0) & (mp[:, 0] < 640) & (mp[:, 1] >= 0) & (mp[:, 1] < 512)
    if ins.sum() < 2:
        pairs.append((g, o, r.inl, sc, 0, 0)); continue
    D = np.linalg.norm(mp[:, None] - C[o][None], axis=2) / U[o]
    D[~ins] = 9
    ri, ci = linear_sum_assignment(D)
    ok = D[ri, ci] < a.max_dist
    align = ok.sum() / ins.sum()
    pairs.append((g, o, r.inl, sc, align, int(ok.sum())))
    if align >= a.min_align:
        links.append((r.inl, g, o, [(int(i), int(j)) for i, j in zip(ri[ok], ci[ok])]))
P = pd.DataFrame(pairs, columns=["g", "o", "inl", "scale", "align", "nmatch"])
P.to_csv(PROJ / f"results/{a.tag}_pairs.csv", index=False)

parent = {}
members = defaultdict(set)  # root -> {(key, idx)}


def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def frames(r):
    return {k for k, _ in members[r]} if members[r] else {r[0]}


for k in C:
    for i in range(len(C[k])):
        n = (k, i); parent[n] = n; members[n] = {n}
used = rej = 0
for _, g, o, mm in sorted(links, key=lambda t: -t[0]):
    # 先檢查整組是否會造成衝突
    bad = False
    for i, j in mm:
        ra, rb = find((g, i)), find((o, j))
        if ra != rb and {k for k, _ in members[ra]} & {k for k, _ in members[rb]}:
            bad = True; break
    if bad:
        rej += 1; continue
    used += 1
    for i, j in mm:
        ra, rb = find((g, i)), find((o, j))
        if ra == rb:
            continue
        if {k for k, _ in members[ra]} & {k for k, _ in members[rb]}:
            continue
        parent[rb] = ra; members[ra] |= members.pop(rb)
rows = []
for r, ms in members.items():
    if find(r) != r:
        continue
    for k, i in ms:
        rows.append((k, i, f"{r[0]}#{r[1]}", len(ms)))
T = pd.DataFrame(rows, columns=["key", "idx", "track", "tlen"])
T.to_csv(PROJ / f"results/{a.tag}_track.csv", index=False)
print(f"配對 {len(P)}：縮放合理 {int(((P.scale >= 0.8) & (P.scale <= 1.25)).sum())}、對齊 ≥{a.min_align} 的 {len(links)}；採用 {used}、因衝突丟掉 {rej}")
tl = T.drop_duplicates("track").tlen
print("軌跡長度分布：", tl.value_counts().sort_index().tail(15).to_dict())
print("長度 ≥5 的軌跡", int((tl >= 5).sum()), "，涵蓋模組", int(tl[tl >= 5].sum()), "；≥10：", int((tl >= 10).sum()), "條、", int(tl[tl >= 10].sum()), "片")
