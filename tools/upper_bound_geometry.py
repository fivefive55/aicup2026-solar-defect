"""E1 幾何上限：GT 位置完全正確，只改輸出形狀時，F1_TIoU 最多損失多少。

形狀：原始 GT、外接矩形、minAreaRect（旋轉矩形）、四邊形（凸包上 approxPolyDP 收斂到 4 點）、凸包。
EO、IR 分開算，另列 G02、G04。結果寫到 reports/exp_E1_upper_bound.md。
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate, load_gt  # noqa: E402

PROJ = Path(__file__).resolve().parent.parent
GT_ROOT = PROJ / "data" / "9_16_train_set"


def bbox(pts):
    x, y = pts[:, 0], pts[:, 1]
    return [[x.min(), y.min()], [x.max(), y.max()]]


def min_rect(pts):
    return cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32))).tolist()


def hull(pts):
    return cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).tolist()


def quad(pts):
    """凸包上用二分搜尋 epsilon，讓 approxPolyDP 剛好收斂到 4 點；收斂不到就退回旋轉矩形。"""
    h = cv2.convexHull(pts.astype(np.float32))
    if len(h) <= 4:
        return h.reshape(-1, 2).tolist()
    peri = cv2.arcLength(h, True)
    lo, hi = 0.0, 0.2 * peri
    for _ in range(40):
        mid = (lo + hi) / 2
        n = len(cv2.approxPolyDP(h, mid, True))
        if n > 4:
            lo = mid
        else:
            hi = mid
    a = cv2.approxPolyDP(h, hi, True)
    return a.reshape(-1, 2).tolist() if len(a) == 4 else min_rect(pts)


SHAPES = {"原始GT": lambda p: p.tolist(), "外接矩形": bbox, "旋轉矩形": min_rect, "四邊形": quad, "凸包": hull}


def main():
    groups = {}
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups[r["frame_id"]] = r["group"]
    subsets = {"全部": sorted(groups),
               "G04": [f for f, g in groups.items() if g == "G04"],
               "G02": [f for f, g in groups.items() if g == "G02"]}

    raw = {}
    for mod in ("EO", "IR"):
        for f in groups:
            d = json.loads((GT_ROOT / "train" / mod / "label" / f"{f}.json").read_text(encoding="utf-8"))
            raw[f"train/{mod}/image/{f}.jpg"] = [(s["label"], np.array(s["points"], dtype=float)) for s in d["shapes"]]

    lines = ["# E1 幾何上限（GT 位置正確、只換輸出形狀）", "",
             "F1_TIoU 依官方算法（tools/evaluate.py）。EO 只有 solar_panel、crack；IR 只有 solar_panel、hotspot。", ""]
    for sub, frames in subsets.items():
        gt_all = load_gt(GT_ROOT, frames, groups)
        for mod in ("EO", "IR"):
            gt = {k: v for k, v in gt_all.items() if f"/{mod}/" in k}
            lines += [f"## {sub}／{mod}（{len(gt)} 張）", "",
                      "| 形狀 | F1_TIoU | solar_panel | hotspot | crack |", "|---|---|---|---|---|"]
            for name, fn in SHAPES.items():
                pred = {k: [{"label": lab, "points": fn(p)} for lab, p in raw[k]] for k in gt}
                r = evaluate(pred, gt)
                fmt = lambda v: "—" if v is None else f"{v:.4f}"
                lines.append(f"| {name} | {r['F1_TIoU']:.4f} | {fmt(r['TIoU_solar_panel'])} | "
                             f"{fmt(r['TIoU_hotspot'])} | {fmt(r['TIoU_crack'])} |")
                print(sub, mod, name, round(r["F1_TIoU"], 4), flush=True)
            lines.append("")
    (PROJ / "reports" / "exp_E1_upper_bound.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
