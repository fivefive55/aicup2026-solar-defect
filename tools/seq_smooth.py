"""E29 跨影像分數平滑：同一片模組在連拍的好幾張影像裡都出現，把它在各張的分數平均，降低單張的雜訊。

做法：每張影像用縮圖相關找最像的前 NCAND 張 → ORB＋RANSAC 單應矩陣（內點比例 ≥ MIN_INL 且內點 ≥ 20 才算同一場景）
→ 把 A 的每片模組中心投影到 B，落在 B 的哪片模組裡就算同一片 → 新分數 = (自己 z ＋ w × 對應模組 z 的平均) / (1 + w)。
z 是全體分數標準化後的值。

本機驗證（灰階整組留出，第 1、2、4 折）：分數用 clean LR（沒看過該折）的 logit 和第二輪 LR，比較平滑前後的 AP、F1@K。
  python tools/seq_smooth.py --folds 124
"""
import argparse
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
import hotspot_classifier as H  # noqa: E402
from module_features import FEATS, ROBUST_FEATS  # noqa: E402

NCAND, MIN_INL, MIN_N = 5, 0.3, 20
orb = cv2.ORB_create(2000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
CFG = {"feat": "orb", "ncand": NCAND}   # E29b：可改成 SIFT＋CLAHE、候選張數


def thumb(g):
    t = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (t - t.mean()) / (t.std() + 1e-6) / 64.0


def build_links(grays, polys):
    """grays: list of uint8 影像；polys: list of list of (n,2) 多邊形。回傳 links[i] = list of (模組 a, 影像 j, 模組 b)。"""
    n = len(grays)
    if CFG["feat"] == "sift":
        sift = cv2.SIFT_create(3000)
        cl = cv2.createCLAHE(2.0, (8, 8))
        kd = [sift.detectAndCompute(cl.apply(g), None) for g in grays]
        knn = cv2.BFMatcher(cv2.NORM_L2)
    else:
        kd = [orb.detectAndCompute(g, None) for g in grays]
    T = np.stack([thumb(g) for g in grays])
    S = T @ T.T
    np.fill_diagonal(S, -9)
    cent = [np.array([p.mean(0) for p in ps], np.float32) if len(ps) else np.zeros((0, 2), np.float32) for ps in polys]
    links = [[] for _ in range(n)]
    npairs = 0
    for i in range(n):
        ka, da = kd[i]
        if da is None or len(ka) < MIN_N:
            continue
        for j in np.argsort(-S[i])[:CFG["ncand"]]:
            kb, db = kd[j]
            if db is None or len(kb) < MIN_N:
                continue
            if CFG["feat"] == "sift":
                m = [p[0] for p in knn.knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
            else:
                m = bf.match(da, db)
            if len(m) < MIN_N:
                continue
            pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
            Hm, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 5.0)
            if Hm is None or mask.sum() < MIN_N or mask.sum() / len(m) < MIN_INL or not len(cent[i]):
                continue
            npairs += 1
            proj = cv2.perspectiveTransform(cent[i][None], Hm)[0]
            for a, (x, y) in enumerate(proj):
                for b, pb_ in enumerate(polys[j]):
                    if cv2.pointPolygonTest(pb_.astype(np.float32), (float(x), float(y)), False) >= 0:
                        links[i].append((a, int(j), b))
                        break
    return links, npairs


def smooth(scores, links, w=1.0):
    """scores: list of np.array（每張影像各模組分數）。"""
    allv = np.concatenate(scores)
    mu, sd = allv.mean(), allv.std() + 1e-9
    z = [(s - mu) / sd for s in scores]
    out = [zz.copy() for zz in z]
    for i, L in enumerate(links):
        acc = {}
        for a, j, b in L:
            acc.setdefault(a, []).append(z[j][b])
        for a, v in acc.items():
            out[i][a] = (z[i][a] + w * np.mean(v)) / (1 + w)
    return out


def f1k(y, s):
    k = int(y.sum())
    return y[np.argsort(-s)[:k]].mean() if k else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="124")
    ap.add_argument("--w", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    ap.add_argument("--feat", default="orb", choices=["orb", "sift"])
    ap.add_argument("--ncand", type=int, default=NCAND)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    CFG.update(feat=a.feat, ncand=a.ncand)
    from cnn_hotspot import load_images
    data = load_images()
    df = pd.read_csv(PROJ / "reports" / "ir_module_features.csv", dtype={"fold": str})
    both = sorted(set(FEATS + ROBUST_FEATS))
    L = ["# E29 跨影像分數平滑（灰階整組留出）", "",
         "| 折 | 影像 | 配對成功的影像對 | 有對應的模組比例 | 分數 | AP 前 | F1@K 前 | " + " | ".join(f"AP/F1@K w={w}" for w in a.w) + " |",
         "|---|---|---|---|---|---|---|" + "---|" * len(a.w)]
    for k in a.folds:
        items = [d for d in data if d["fold"] == k]
        sub = df[df.fold == k].set_index(["frame_id", "idx"])
        grays = [np.clip(d["gray"], 0, 255).astype(np.uint8) for d in items]
        polys = [d["polys"] for d in items]
        links, npairs = build_links(grays, polys)
        cover = np.mean([len({a for a, _, _ in Ls}) / max(len(p), 1) for Ls, p in zip(links, polys)])
        X = [sub.loc[[(d["fid"], i) for i in range(len(d["polys"]))]] for d in items]
        y = np.concatenate([d["y"] for d in items])
        first = pickle.load(open(PROJ / "models" / f"hotspot_clean_not{k}.pkl", "rb"))
        lg = [first.decision_function(x[FEATS].values) for x in X]
        flat = np.concatenate(lg)
        hi = flat >= np.percentile(flat, 99.5); lo = flat <= np.percentile(flat, 70)
        Xb = np.concatenate([x[both].values for x in X])
        s2f = H.make("lr").fit(np.vstack([Xb[hi], Xb[lo]]), np.r_[np.ones(hi.sum()), np.zeros(lo.sum())]).decision_function(Xb)
        cuts = np.cumsum([0] + [len(p) for p in polys])
        s2 = [s2f[cuts[i]:cuts[i + 1]] for i in range(len(polys))]
        for name, sc in (("第一輪 LR", lg), ("第二輪 LR", s2)):
            base = np.concatenate(sc)
            cells = []
            for w in a.w:
                sm = np.concatenate(smooth(sc, links, w))
                cells.append(f"{average_precision_score(y, sm):.3f}/{f1k(y, sm):.3f}")
            L.append(f"| {k} | {len(items)} | {npairs} | {cover:.2f} | {name} | {average_precision_score(y, base):.3f} | "
                     f"{f1k(y, base):.3f} | " + " | ".join(cells) + " |")
            print(L[-1], flush=True)
    (PROJ / "reports" / f"exp_E29_seqsmooth{a.tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
