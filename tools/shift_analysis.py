"""E11 測試集和訓練集的 IR 差異（只算統計，不看測試影像）。

  python tools/shift_analysis.py     # → reports/exp_E11_shift.md

- 每張 IR 影像算：模組數、模組面積比例、非黑區亮度平均／標準差、最熱模組的 d_p99、分類器（clean_all）判成 hotspot 的片數。
- 訓練集用 GT 框，依 group 分；測試集用全資料 YOLO 的框（test_pred_fall.json），分灰階／偽彩色。
- 「最像哪一組」：用影像層級統計（標準化後）找最近的訓練 group，只當參考。
"""
import csv
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from module_features import FEATS, gray_of, module_feats  # noqa: E402
from postprocess import process  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402

STATS = ["n_mod", "mod_area", "gray_mean", "gray_std", "top_d_p99", "n_hot"]


def image_stats(rgb, polys, clf):
    g = gray_of(rgb)
    nb = rgb.max(axis=2) > 8
    H, W = g.shape
    f = module_feats(rgb, polys) if polys else []
    p = clf.predict_proba(np.array([[d[c] for c in FEATS] for d in f]))[:, 1] if f else np.zeros(0)
    import cv2
    areas = [cv2.contourArea(np.asarray(q, np.float32)) for q in polys] or [0]
    return {"n_mod": len(polys), "mod_area": float(np.median(areas)) / (H * W),
            "gray_mean": float(g[nb].mean()) if nb.any() else 0.0, "gray_std": float(g[nb].std()) if nb.any() else 0.0,
            "top_d_p99": max((d["d_p99"] for d in f), default=0.0), "n_hot": int((p > 0.5).sum())}


def main():
    clf = pickle.load(open(PROJ / "models" / "hotspot_clean_all.pkl", "rb"))
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        groups = {r["frame_id"]: r["group"] for r in csv.DictReader(fh)}
    rows = []
    tr = PROJ / "data" / "9_16_train_set" / "train" / "IR"
    for fid, g in sorted(groups.items()):
        d = json.loads((tr / "label" / f"{fid}.json").read_text(encoding="utf-8"))
        polys = [s["points"] for s in d["shapes"] if len(s["points"]) >= 3]
        rgb = np.asarray(Image.open(tr / "image" / f"{fid}.jpg").convert("RGB"))
        r = image_stats(rgb, polys, clf)
        r.update(src="train", grp=g, gt_hot=sum(s["label"] == "hotspot" for s in d["shapes"]))
        rows.append(r)
    raw = json.loads((PROJ / "results" / "5080_all" / "out" / "test_pred_fall.json").read_text(encoding="utf-8"))
    ir = {k: [{**o, "label": "solar_panel"} for o in v if o["label"] in ("solar_panel", "hotspot")]
          for k, v in raw.items() if "/IR/" in k}
    pp = process(ir, {"solar_panel": 0.3, "hotspot": 0.2, "crack": 0.2}, {})
    for k, objs in sorted(pp.items()):
        rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
        r = image_stats(rgb, [o["points"] for o in objs], clf)
        r.update(src="test", grp="偽彩色" if is_pseudo_color(rgb) else "灰階", gt_hot=None)
        rows.append(r)

    def summary(sel):
        a = {s: np.array([r[s] for r in sel], float) for s in STATS}
        return (f"| {len(sel)} | {np.median(a['n_mod']):.0f} | {np.median(a['mod_area']) * 100:.2f}% | "
                f"{np.median(a['gray_mean']):.0f} | {np.median(a['gray_std']):.0f} | {np.median(a['top_d_p99']):.0f} | "
                f"{(a['n_hot'] > 0).mean():.2f} | {a['n_hot'].sum() / len(sel):.2f} |")

    L = ["# E11 測試集和訓練集的 IR 差異（統計，不看測試影像）", "",
         "訓練用 GT 框，測試用全資料 YOLO 的框；判成 hotspot = clean_all 機率 > 0.5。", "",
         "| 來源 | 影像數 | 模組數中位數 | 模組面積中位數 | 亮度平均 | 亮度標準差 | 最熱模組 d_p99 | 有判出 hotspot 的影像比例 | 每張判出幾片 | 每張 GT hotspot |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for r in rows:
        by[(r["src"], r["grp"])].append(r)
    for (src, g), sel in sorted(by.items()):
        gt = f"{np.mean([r['gt_hot'] for r in sel]):.2f}" if src == "train" else "?"
        L.append(f"| {src} {g} " + summary(sel) + f" {gt} |")
    # 最像哪一組（影像層級統計標準化後的最近 group 中心）
    feats = ["n_mod", "mod_area", "gray_mean", "gray_std"]
    trn = [r for r in rows if r["src"] == "train"]
    X = np.array([[np.log1p(r["n_mod"]), np.log(r["mod_area"] + 1e-6), r["gray_mean"], r["gray_std"]] for r in trn])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    cent = {g: ((X[[i for i, r in enumerate(trn) if r["grp"] == g]] - mu) / sd).mean(0) for g in sorted({r["grp"] for r in trn})}
    L += ["", "## 測試影像最像哪一組訓練場景（影像層級統計，只當參考）", "", "| 測試 | 最近的訓練組（張數） |", "|---|---|"]
    for g in ("灰階", "偽彩色"):
        c = Counter()
        for r in by[("test", g)]:
            x = (np.array([np.log1p(r["n_mod"]), np.log(r["mod_area"] + 1e-6), r["gray_mean"], r["gray_std"]]) - mu) / sd
            c[min(cent, key=lambda k: np.sum((cent[k] - x) ** 2))] += 1
        L.append(f"| {g} | " + "、".join(f"{k} {v}" for k, v in c.most_common()) + " |")
    (PROJ / "reports" / "exp_E11_shift.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
