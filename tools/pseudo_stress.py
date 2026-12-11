"""E14 偽彩色壓力考卷：訓練 IR → 亮度範圍調整（含高溫端飽和）→ 上色 → （JPEG）→ BT.601 灰階 → 分類器。

  python tools/pseudo_stress.py [--quick]      # → reports/exp_E14_stress.md、reports/e14_stress.csv

目的（reports/下一步實驗_1120.md 第 1 項）：找出能重現測試偽彩色低對比（最熱模組 d_p99 中位數 ≤ 15、全圖 gray_std 約 50）
而且讓分類器 F1 掉到 0.40 以下的組合，凍結成考卷。只用訓練影像和通用色表，不用測試影像的任何資訊。

- 色表：開發用 inferno、plasma、magma；**留出評分用** hot、ironbow（自製的經典鐵紅：黑→紫→紅→橘→黃→白）、jet（亮度不單調）。
- 亮度範圍（每張圖自己的非黑像素百分位，模擬相機自動調整）：
    full   ：不調整
    stretch：p2→0、p98→255
    sat1   ：p2→60、p98→320，超過 255 截斷（高溫端飽和）
    sat2   ：p2→120、p98→420，飽和更嚴重
- JPEG：無／品質 85。框外原本黑的地方維持黑色。
- 分類器：hotspot_clean_not{k}（整組留出），門檻 0.5，模組位置用 GT 框（YOLO 框是實驗 3）。
"""
import argparse
import csv
import io
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from module_features import FEATS, gray_of, module_feats  # noqa: E402

TRAIN = PROJ / "data" / "9_16_train_set" / "train" / "IR"
DEV = ("inferno", "plasma", "magma")
HELD = ("hot", "ironbow", "jet")
RANGES = {"full": None, "stretch": (0, 255), "sat1": (60, 320), "sat2": (120, 420)}


def ironbow_lut():
    """經典鐵紅色表（自製，不是任何相機的官方表）：黑→深紫→紅→橘→黃→白，分段線性。"""
    knots = [(0, (0, 0, 0)), (40, (40, 0, 90)), (90, (130, 0, 150)), (140, (210, 30, 70)),
             (185, (250, 110, 0)), (225, (255, 200, 30)), (255, (255, 255, 230))]
    lut = np.zeros((256, 3), np.float32)
    for (a, ca), (b, cb) in zip(knots, knots[1:]):
        for i in range(a, b + 1):
            t = (i - a) / (b - a)
            lut[i] = np.array(ca) * (1 - t) + np.array(cb) * t
    return lut.astype(np.uint8)


def lut_of(name):
    if name == "ironbow":
        return ironbow_lut()
    cm = {"inferno": cv2.COLORMAP_INFERNO, "plasma": cv2.COLORMAP_PLASMA, "magma": cv2.COLORMAP_MAGMA,
          "hot": cv2.COLORMAP_HOT, "jet": cv2.COLORMAP_JET}[name]
    return cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(1, -1), cm)[0][:, ::-1].copy()   # RGB


def transform(rgb, lut, rng, jpeg):
    g = gray_of(rgb)
    nb = rgb.max(axis=2) > 8
    if rng is not None and nb.sum() > 50:
        lo, hi = np.percentile(g[nb], [2, 98])
        a, b = rng
        g = a + (g - lo) * (b - a) / max(hi - lo, 1.0)
    g = np.clip(np.round(g), 0, 255).astype(np.uint8)
    out = lut[g] if lut is not None else np.stack([g] * 3, axis=2)
    out[~nb] = 0
    if jpeg:
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, format="JPEG", quality=85)
        out = np.asarray(Image.open(buf).convert("RGB")).copy()
        out[~nb] = 0
    return out


def load_data(limit=None):
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        folds = {r["frame_id"]: r["fold"] for r in csv.DictReader(fh)}
    data = []
    for fid in sorted(folds):
        d = json.loads((TRAIN / "label" / f"{fid}.json").read_text(encoding="utf-8"))
        sh = [s for s in d["shapes"] if len(s["points"]) >= 3]
        if sh:
            data.append((fid, folds[fid], np.asarray(Image.open(TRAIN / "image" / f"{fid}.jpg").convert("RGB")),
                         [s["points"] for s in sh], np.array([s["label"] == "hotspot" for s in sh])))
    if limit:   # 快速試跑：保留所有有 hotspot 的影像，再加一些沒有的
        pos = [x for x in data if x[4].any()]
        neg = [x for x in data if not x[4].any()][: max(0, limit - len(pos))]
        data = pos[:limit] + neg
    return data


def run_cell(data, models, lut, rng, jpeg):
    tp = npred = npos = 0
    top, gstd = [], []
    for fid, k, rgb, polys, y in data:
        img = transform(rgb, lut, rng, jpeg)
        f = module_feats(img, polys)
        p = models[k].predict_proba(np.array([[x[c] for c in FEATS] for x in f]))[:, 1] > 0.5
        tp += int((p & y).sum()); npred += int(p.sum()); npos += int(y.sum())
        top.append(max(x["d_p99"] for x in f))
        g = gray_of(img); nb = img.max(axis=2) > 8
        gstd.append(float(g[nb].std()) if nb.any() else 0.0)
    P, R = tp / max(npred, 1), tp / max(npos, 1)
    return {"P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0, "n_pred": npred,
            "d_p99_med": float(np.median(top)), "gray_std_med": float(np.median(gstd))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只跑幾格、少量影像，量時間")
    a = ap.parse_args()
    data = load_data(limit=300 if a.quick else None)
    models = {k: pickle.load(open(PROJ / "models" / f"hotspot_clean_not{k}.pkl", "rb")) for k in "12345"}
    cells = [("gray", None, "full", False)]
    for cm in DEV + HELD:
        for rn in RANGES:
            for jp in (False, True):
                cells.append((cm, cm, rn, jp))
    if a.quick:
        cells = cells[:1] + [c for c in cells if c[0] == "hot" and not c[3]]
    rows = []
    for name, cm, rn, jp in cells:
        r = run_cell(data, models, lut_of(cm) if cm else None, RANGES[rn], jp)
        r.update(colormap=name, range=rn, jpeg=jp, set="留出" if name in HELD else ("開發" if name in DEV else "原圖"))
        rows.append(r)
        print(f"{name:8s} {rn:8s} jpeg={int(jp)}  P {r['P']:.3f} R {r['R']:.3f} F1 {r['F1']:.3f}  "
              f"判 {r['n_pred']}  d_p99 {r['d_p99_med']:.0f}  gray_std {r['gray_std_med']:.0f}", flush=True)
    if a.quick:
        return
    with open(PROJ / "reports" / "e14_stress.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    L = ["# E14 偽彩色壓力考卷（訓練 IR，GT 框，hotspot_clean 整組留出，門檻 0.5）", "",
         "測試偽彩色的目標統計（E11，YOLO 框）：最熱模組 d_p99 中位數 8、全圖 gray_std 中位數 52。", "",
         "| 色表 | 用途 | 亮度範圍 | JPEG | precision | recall | F1 | 判成 hotspot | d_p99 中位數 | gray_std 中位數 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['colormap']} | {r['set']} | {r['range']} | {'85' if r['jpeg'] else '—'} | {r['P']:.3f} | {r['R']:.3f} | "
                 f"**{r['F1']:.3f}** | {r['n_pred']} | {r['d_p99_med']:.0f} | {r['gray_std_med']:.0f} |")
    (PROJ / "reports" / "exp_E14_stress.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
