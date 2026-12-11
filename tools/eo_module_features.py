"""每片 EO 模組的特徵（判斷是不是 crack 用）。GT 框和模型預測的框都能用。

  python tools/eo_module_features.py        # 全部訓練 EO 的 GT 模組 → reports/eo_module_features.csv

- 和 IR 一樣只用「和同影像其他模組比」的相對值（z 分數、和中位數的比），不用絕對亮度，避免認出場景。
- 裂紋（玻璃破裂）在 EO 上通常是亮或暗的細線、碎紋 → 邊緣密度、Sobel 梯度、Laplacian 變異、亮暗像素比例變高。
- 模組遮罩先內縮 4 像素，避開模組邊框和框外黑底造成的假邊緣。
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
TRAIN = PROJ / "data" / "9_16_train_set" / "train" / "EO"
BASE = ["edge", "grad", "lapvar", "std", "bright", "dark", "sat", "mean"]
EO_FEATS = [f"z_{b}" for b in BASE] + [f"r_{b}" for b in ("edge", "grad", "lapvar", "std")] + ["rank_edge", "rank_grad"]


def robust(v):
    v = np.asarray(v, np.float64)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826 if len(v) > 2 else 0.0
    return med, mad


def eo_module_feats(rgb, polys):
    H, W = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    nonblack = rgb.max(axis=2) > 8
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 150) > 0
    g = gray.astype(np.float32)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    kern = np.ones((9, 9), np.uint8)
    st = []
    for p in polys:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(p, np.float32)).astype(np.int32)], 1)
        m = cv2.erode(m, kern).astype(bool) & nonblack
        if m.sum() < 30:
            st.append({b: 0.0 for b in BASE})
            continue
        v = g[m]
        med = float(np.median(v))
        st.append({"edge": float(edges[m].mean()), "grad": float(grad[m].mean()), "lapvar": float(lap[m].var()),
                   "std": float(v.std()), "bright": float((v > med + 40).mean()), "dark": float((v < med - 40).mean()),
                   "sat": float(sat[m].mean()), "mean": float(v.mean())})
    ref = {b: robust([s[b] for s in st]) for b in BASE}
    arr = {b: np.array([s[b] for s in st]) for b in ("edge", "grad")}
    out = []
    for s in st:
        d = {f"z_{b}": (s[b] - ref[b][0]) / (ref[b][1] + 1e-3 + 0.05 * abs(ref[b][0])) for b in BASE}
        d.update({f"r_{b}": s[b] / (ref[b][0] + 1e-3) for b in ("edge", "grad", "lapvar", "std")})
        d["rank_edge"] = float((arr["edge"] < s["edge"]).mean())
        d["rank_grad"] = float((arr["grad"] < s["grad"]).mean())
        out.append(d)
    return out


def main():
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        folds = {r["frame_id"]: r for r in csv.DictReader(fh)}
    rows = []
    for fid in sorted(folds):
        d = json.loads((TRAIN / "label" / f"{fid}.json").read_text(encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        if not shapes:
            continue
        rgb = np.asarray(Image.open(TRAIN / "image" / f"{fid}.jpg").convert("RGB"))
        for i, (s, f) in enumerate(zip(shapes, eo_module_feats(rgb, [s["points"] for s in shapes]))):
            rows.append({"frame_id": fid, "idx": i, "group": folds[fid]["group"], "fold": folds[fid]["fold"],
                         "y": int(s["label"] == "crack"), **f})
    dst = PROJ / "reports" / "eo_module_features.csv"
    with open(dst, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} 片模組（crack {sum(r['y'] for r in rows)}）→ {dst}")


if __name__ == "__main__":
    main()
