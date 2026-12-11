"""E4 第 1 步：每個異常（hotspot／crack）抽特徵，給成因分類器用。

  python tools/cause_features.py            # → reports/e4_features.csv

- 這裡用 GT 多邊形算特徵（上限）；測試時要換成模型預測的框，函式 features_for_frame 兩種都能用。
- 特徵分三種（欄名前綴）：
  f_  物理／幾何：大小、長寬比、亮度對比、熱區比例、另一個模態有沒有異常、模組數量
  s_  場景外觀：整張影像的亮度和顏色（能認出場景，但遇到新場景不一定可靠，分開評估）
- 影像用 PIL 讀（路徑有中文，cv2.imread 讀不到）。
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
TRAIN = PROJ / "data" / "9_16_train_set" / "train"
ANOM = ("hotspot", "crack")


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def poly_mask(shape, pts):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts, np.float32)).astype(np.int32)], 1)
    return m.astype(bool)


def rect_stats(pts):
    (_, _), (w, h), _ = cv2.minAreaRect(np.asarray(pts, np.float32))
    a = cv2.contourArea(np.asarray(pts, np.float32))
    return a, max(w, h) / max(min(w, h), 1e-6)


def frame_objects(shapes):
    """[(label, points)]；模組 = solar_panel + 異常（異常框就是整片模組）。"""
    return [(s["label"], s["points"]) for s in shapes if len(s["points"]) >= 3]


def image_feats(rgb, objs, mod):
    """一張影像裡每個異常的特徵 + 這張影像的共用特徵。回傳 (共用 dict, [每個異常的 dict])。"""
    H, W = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    nonblack = rgb.max(axis=2) > 8
    areas = [rect_stats(p)[0] for _, p in objs] or [1.0]
    med_area = float(np.median(areas))
    # 每片模組的平均亮度 → 這張影像「一般模組」的亮度參考
    mod_means = []
    for lab, p in objs:
        m = poly_mask(rgb.shape, p) & nonblack
        if m.sum() > 20:
            mod_means.append(float(gray[m].mean()))
    ref = float(np.median(mod_means)) if mod_means else float(gray[nonblack].mean() if nonblack.any() else 0)
    spread = float(np.std(mod_means)) if len(mod_means) > 1 else 0.0
    nb = gray[nonblack] if nonblack.any() else np.zeros(1, np.float32)
    common = {
        f"f_n_{mod}": len(objs),
        f"f_modarea_{mod}": med_area / (H * W),
        f"s_gray_mean_{mod}": float(nb.mean()),
        f"s_gray_std_{mod}": float(nb.std()),
    }
    if mod == "EO":
        px = rgb[nonblack] if nonblack.any() else np.zeros((1, 3))
        common.update({"s_eo_r": float(px[:, 0].mean()), "s_eo_g": float(px[:, 1].mean()),
                       "s_eo_b": float(px[:, 2].mean())})
    per = []
    for lab, p in objs:
        if lab not in ANOM:
            continue
        a, asp = rect_stats(p)
        m = poly_mask(rgb.shape, p) & nonblack
        v = gray[m] if m.sum() > 5 else np.array([ref], np.float32)
        p99 = float(np.percentile(v, 99))
        thr = (ref + p99) / 2
        hot = m & (gray > thr)
        elong = 1.0
        ys, xs = np.nonzero(hot)
        if len(xs) > 10:
            ev = np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64)))
            elong = float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))
        per.append({
            "label": lab, "points": p,
            "f_relarea": a / med_area, "f_aspect": asp,
            "f_z_mean": (float(v.mean()) - ref) / (spread + 1.0),
            "f_z_p99": (p99 - ref) / (spread + 1.0),
            "f_in_std": float(v.std()),
            "f_hot_frac": float(hot.sum() / max(m.sum(), 1)),
            "f_hot_elong": elong,
            "f_n_same": sum(1 for l, _ in objs if l == lab),
        })
    return common, per


def features_for_frame(eo_rgb, eo_objs, ir_rgb, ir_objs):
    """一組影格（EO + IR）→ 每個異常一列特徵。objs 可以是 GT，也可以是模型預測。"""
    ce, pe = image_feats(eo_rgb, eo_objs, "EO")
    ci, pi = image_feats(ir_rgb, ir_objs, "IR")
    common = {**ce, **ci,
              "f_nC_EO": sum(1 for l, _ in eo_objs if l == "crack"),
              "f_nH_IR": sum(1 for l, _ in ir_objs if l == "hotspot")}
    rows = []
    for mod, per in (("EO", pe), ("IR", pi)):
        for d in per:
            r = {**common, **d, "mod": mod}
            r["f_other"] = common["f_nC_EO"] if d["label"] == "hotspot" else common["f_nH_IR"]
            rows.append(r)
    return rows


def main():
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        folds = {r["frame_id"]: r for r in csv.DictReader(fh)}
    out = []
    for fid in sorted(folds):
        lab = {m: json.loads((TRAIN / m / "label" / f"{fid}.json").read_text(encoding="utf-8")) for m in ("EO", "IR")}
        if not any(s["label"] in ANOM for m in lab for s in lab[m]["shapes"]):
            continue
        objs = {m: frame_objects(lab[m]["shapes"]) for m in lab}
        reasons = {m: [s.get("reason", "").strip() for s in lab[m]["shapes"]
                       if s["label"] in ANOM and len(s["points"]) >= 3] for m in lab}
        rows = features_for_frame(read_rgb(TRAIN / "EO" / "image" / f"{fid}.jpg"), objs["EO"],
                                  read_rgb(TRAIN / "IR" / "image" / f"{fid}.jpg"), objs["IR"])
        k = {"EO": 0, "IR": 0}
        for r in rows:
            r.pop("points")
            r["reason"] = reasons[r["mod"]][k[r["mod"]]]
            k[r["mod"]] += 1
            g = folds[fid]["group"]
            r.update(frame_id=fid, group=g, fold=folds[fid]["fold"], cause=f"{g}:{r['label']}")
            out.append(r)
    cols = ["frame_id", "group", "fold", "mod", "label", "cause", "reason"]
    cols += sorted({c for r in out for c in r} - set(cols))
    dst = PROJ / "reports" / "e4_features.csv"
    with open(dst, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} 個異常 → {dst}")


if __name__ == "__main__":
    main()
