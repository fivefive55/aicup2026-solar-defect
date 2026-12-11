"""E32 部分飽和排序器：找「模組有一部分在影像最亮帶（≥ 該張 p98 亮度）、但不是整片都在」的模組。
分數 = 最大亮帶連通塊佔模組面積 ×（整片在亮帶的比例 < 0.6）；另算未進亮帶部分和同張中位數的差。
  考卷（亮度分位數對應的第 1、2、4 折，GT 框）：看它能補到多少 v25 流程（第二輪 LR 前 0.59 倍）漏掉的熱點。
  測試：v25 沒選的偽彩色模組依此分數取前 N 片 → 探針。
  python tools/partial_sat.py --bench --folds 124
  python tools/partial_sat.py --test --src submissions/solar_v25_topk4.json --n 330 --out submissions/solar_v32_partsat.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from aug_qm import bt601, qmap  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402

WHOLE = 0.6


def psat(lum, nb, polys):
    """回傳每片模組 (score, blob, whole, unsat_d)。"""
    v = lum[nb]
    t = np.percentile(v, 98)
    hot = (lum >= t) & nb
    H, W = lum.shape
    means, out = [], []
    masks = []
    for p in polys:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
        m = (m > 0) & nb
        masks.append(m)
        means.append(lum[m].mean() if m.sum() > 5 else np.nan)
    med = np.nanmedian(means)
    for m in masks:
        a = int(m.sum())
        if a < 20:
            out.append((0.0, 0.0, 0.0, 0.0)); continue
        h = (hot & m).astype(np.uint8)
        whole = h.sum() / a
        n, _, st, _ = cv2.connectedComponentsWithStats(h, connectivity=8)
        blob = st[1:, cv2.CC_STAT_AREA].max() / a if n > 1 else 0.0
        rest = lum[m & ~hot]
        ud = (rest.mean() - med) if len(rest) else 0.0
        out.append((blob * (whole < WHOLE), blob, whole, ud))
    return out


def bench(folds):
    from cnn_hotspot import load_images
    from bench_qm import run_pipeline
    Q = np.load(PROJ / "results" / "test_pseudo_lumq.npy")
    data = load_images()
    for k in folds:
        items = [d for d in data if d["fold"] == k]
        df = pd.read_pickle(PROJ / "results" / f"bench_qm_f{k}_d0.pkl")
        rng = np.random.default_rng(100)          # 和 bench_qm 的 qm0 同一組抽樣
        ps = []
        for it in items:
            rgb = np.repeat(np.clip(it["gray"], 0, 255).astype(np.uint8)[..., None], 3, axis=2)
            q = qmap(rgb, Q[rng.integers(len(Q))])
            ps += psat(q[..., 0].astype(np.float32), q.max(axis=2) > 8, [p.tolist() for p in it["polys"]])
        P = np.array(ps)
        y = df.y.values; nh = int(y.sum())
        _, s2 = run_pipeline(df, k)
        sel = np.zeros(len(y), bool); sel[np.argsort(-s2)[:int(round(0.59 * nh))]] = True
        rest = ~sel
        for n_mult in (0.3, 0.6):
            n = max(int(round(n_mult * nh)), 1)
            idx = np.where(rest)[0][np.argsort(-P[rest, 0])[:n]]
            print(f"折{k}：熱點 {nh}，v25 流程前 0.59 倍抓到 {int(y[sel].sum())}；部分飽和在剩下的取前 {n_mult} 倍 = {n} 片，"
                  f"命中 {int(y[idx].sum())}（{y[idx].mean():.2f}），隨機 {y[rest].mean():.3f}", flush=True)


def test(src, n, out):
    d = json.loads(Path(src).read_text(encoding="utf-8"))
    reason = next(o["reason"] for v in d.values() for o in v if o["label"] == "hotspot")
    rows = []
    for k, objs in d.items():
        if "/IR/" not in k or not objs:
            continue
        rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
        if not is_pseudo_color(rgb):
            continue
        ps = psat(bt601(rgb.astype(np.float32)), rgb.max(axis=2) > 8, [o["points"] for o in objs])
        for i, (o, s) in enumerate(zip(objs, ps)):
            if o["label"] == "solar_panel":
                rows.append((k, i, *s))
    t = pd.DataFrame(rows, columns=["key", "idx", "score", "blob", "whole", "ud"]).nlargest(n, "score")
    for k, i in zip(t.key, t.idx):
        d[k][i]["label"] = "hotspot"; d[k][i]["reason"] = reason
    Path(out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"新增 {len(t)} 片（{t.key.nunique()} 張；分數門檻 {t.score.min():.3f}、整片亮帶比例中位數 {t.whole.median():.2f}）"
          f" → hotspot 共 {sum(o['label'] == 'hotspot' for v in d.values() for o in v)} → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--folds", default="124")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--src"); ap.add_argument("--out"); ap.add_argument("--n", type=int, default=330)
    a = ap.parse_args()
    if a.bench:
        bench(a.folds)
    if a.test:
        test(a.src, a.n, a.out)
