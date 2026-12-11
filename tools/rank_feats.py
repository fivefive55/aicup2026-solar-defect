"""E34 完全「排名不變」的模組特徵：每張影像的亮度先換成名次百分位（同值取平均名次），所以任何單調的上色、拉亮、截頂都不改變特徵
→ 灰階整組留出 ≈ 偽彩色的表現（E33 已確認殘差特徵在灰階和測試樣版本上相同）。

特徵（全部在名次影像上算）：
  分位數：q50、q75、q90、q99、qcon = q99 − q50
  高名次面積：h98（名次 ≥ 98 的比例）、h95、blob98（≥ 98 的最大連通塊／面積）
  鄰居差：q90、q99、h95 減最近 6 片的中位數（nq90、nq99、nh95）
  ＋ E33 殘差特徵（resid_feats.RF）
評估（整組留出，訓練拿掉可疑漏標）：
  現行 FEATS＋LR：灰階版、測試樣版（bench_qm 的 qm0 特徵）
  排名特徵＋LR、排名特徵＋HGB（淺）：灰階版、測試樣版
  python tools/rank_feats.py --build --eval
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from resid_feats import RF, rank_img, resid_feats  # noqa: E402

QF = ["q50", "q75", "q90", "q99", "qcon", "h98", "h95", "blob98", "nq90", "nq99", "nh95"]
ALLF = QF + RF


def rank_feats(lum, nb, polys):
    rk = rank_img(lum.astype(np.float32), nb)
    H, W = rk.shape
    out, cents = [], []
    for p in polys:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
        m = (m > 0) & nb
        cents.append(np.asarray(p, np.float32).mean(0))
        v = rk[m] if m.sum() > 5 else np.zeros(6, np.float32)
        q = np.percentile(v, [50, 75, 90, 99])
        h = ((rk >= 98) & m).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(h, connectivity=8)
        a = max(int(m.sum()), 1)
        out.append({"q50": q[0], "q75": q[1], "q90": q[2], "q99": q[3], "qcon": q[3] - q[0],
                    "h98": float(h.sum() / a), "h95": float(((rk >= 95) & m).sum() / a),
                    "blob98": float(st[1:, cv2.CC_STAT_AREA].max() / a) if n > 1 else 0.0})
    C = np.array(cents)
    for i, o in enumerate(out):
        d = np.linalg.norm(C - C[i], axis=1); d[i] = np.inf
        nn = np.argsort(d)[:min(6, len(out) - 1)]
        for c in ("q90", "q99", "h95"):
            o["n" + c] = o[c] - float(np.median([out[k][c] for k in nn])) if len(nn) else 0.0
    r = resid_feats(lum, nb, polys)
    return [{**a, **b} for a, b in zip(out, r)]


def build():
    from aug_qm import qmap
    from cnn_hotspot import load_images
    Q = np.load(PROJ / "results" / "test_pseudo_lumq.npy")
    data = load_images()
    for mode in ("gray", "qm"):
        rows = []
        rng = {k: np.random.default_rng(100) for k in "12345"}
        for it in data:
            rgb = np.repeat(np.clip(it["gray"], 0, 255).astype(np.uint8)[..., None], 3, axis=2)
            if mode == "qm":
                rgb = qmap(rgb, Q[rng[it["fold"]].integers(len(Q))])
            f = rank_feats(rgb[..., 0].astype(np.float32), rgb.max(axis=2) > 8, it["polys"])
            rows += [{"frame_id": it["fid"], "idx": i, "fold": it["fold"], "y": int(it["y"][i]), **x} for i, x in enumerate(f)]
        pd.DataFrame(rows).to_pickle(PROJ / "results" / f"rankf_{mode}.pkl")
        print(f"{mode}: {len(rows)}", flush=True)


def evaluate():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score
    import hotspot_classifier as H
    from module_features import FEATS
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    susk = set(zip(sus.frame_id, sus.idx))
    base = pd.read_csv(PROJ / "reports" / "ir_module_features.csv", dtype={"fold": str})
    G = pd.read_pickle(PROJ / "results" / "rankf_gray.pkl"); Qd = pd.read_pickle(PROJ / "results" / "rankf_qm.pkl")
    for d in (G, Qd):
        d["sus"] = [(a, b) in susk for a, b in zip(d.frame_id, d.idx)]

    def f1k(y, s):
        k = int(y.sum()); return y[np.argsort(-s)[:k]].mean() if k else float("nan")

    def hgb():
        return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=40,
                                              l2_regularization=1.0, random_state=0)
    L = ["# E34 排名不變特徵（整組留出；AP ／ F1@K）", "",
         "| 折 | 熱點 | 現行 FEATS 灰階 | 現行 FEATS 測試樣 | 排名 LR 灰階 | 排名 LR 測試樣 | 排名 HGB 灰階 | 排名 HGB 測試樣 |",
         "|---|---|---|---|---|---|---|---|"]
    for k in "124":
        cells = []
        trb = base[(base.fold != k)].copy()
        trb["sus"] = [(a, b) in susk for a, b in zip(trb.frame_id, trb.idx)]
        trb = trb[~trb.sus]
        lr0 = H.make("lr").fit(trb[FEATS].values, trb.y.values)
        teg = base[base.fold == k]
        s = lr0.decision_function(teg[FEATS].values); cells.append((teg.y.values, s))
        bq = pd.read_pickle(PROJ / "results" / f"bench_qm_f{k}_d0.pkl")
        s = lr0.decision_function(bq[FEATS].values); cells.append((bq.y.values, s))
        for mk in (lambda: H.make("lr"), hgb):
            tr = G[(G.fold != k) & ~G.sus]
            m = mk().fit(tr[ALLF].values, tr.y.values)
            for D in (G, Qd):
                te = D[D.fold == k]
                sc = m.decision_function(te[ALLF].values) if hasattr(m, "decision_function") else m.predict_proba(te[ALLF].values)[:, 1]
                cells.append((te.y.values, sc))
        L.append(f"| {k} | {int(cells[0][0].sum())} | " + " | ".join(f"{average_precision_score(y, s):.3f}／{f1k(y, s):.2f}" for y, s in cells) + " |")
        print(L[-1], flush=True)
    (PROJ / "reports" / "exp_E34_rank.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    if a.eval:
        evaluate()
