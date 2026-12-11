"""E9 偽彩色模擬：訓練 IR 用常見調色盤上色 → BT.601 轉灰階（和測試時的處理一樣）→ hotspot 分類器還準不準。

  python tools/pseudo_sim.py      # → reports/exp_E9_pseudo.md

- 調色盤只用 OpenCV 內建的通用色表（jet、turbo、inferno、hot、plasma），**沒有用測試影像的任何資訊**。
- 框外原本是黑的：上色後把原本黑的地方設回黑色（測試影像框外也是黑的）。
- 分類器：E8 採用版 hotspot_clean_not{k}.pkl（整組留出），門檻 0.5；模組位置用 GT 框。
"""
import csv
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
MAPS = {"原圖（灰階）": None, "jet": cv2.COLORMAP_JET, "turbo": cv2.COLORMAP_TURBO,
        "inferno": cv2.COLORMAP_INFERNO, "hot": cv2.COLORMAP_HOT, "plasma": cv2.COLORMAP_PLASMA}


def colorize(rgb, cmap):
    if cmap is None:
        return rgb
    g = gray_of(rgb).round().clip(0, 255).astype(np.uint8)
    out = cv2.applyColorMap(g, cmap)[..., ::-1].copy()     # BGR → RGB
    out[rgb.max(axis=2) <= 8] = 0
    return out


def lum_monotonic(cmap):
    """色表轉回 BT.601 灰階後，是不是隨原始亮度單調遞增（Spearman 相關）。"""
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(1, -1), cmap)[0][:, ::-1].astype(np.float32)
    y = 0.299 * lut[:, 0] + 0.587 * lut[:, 1] + 0.114 * lut[:, 2]
    r = np.argsort(np.argsort(y))
    return float(np.corrcoef(r, np.arange(256))[0, 1])


def main():
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        folds = {r["frame_id"]: r["fold"] for r in csv.DictReader(fh)}
    models = {k: pickle.load(open(PROJ / "models" / f"hotspot_clean_not{k}.pkl", "rb")) for k in set(folds.values())}
    data = []
    for fid in sorted(folds):
        d = json.loads((TRAIN / "label" / f"{fid}.json").read_text(encoding="utf-8"))
        sh = [s for s in d["shapes"] if len(s["points"]) >= 3]
        if sh:
            data.append((fid, np.asarray(Image.open(TRAIN / "image" / f"{fid}.jpg").convert("RGB")),
                         [s["points"] for s in sh], np.array([s["label"] == "hotspot" for s in sh])))
    L = ["# E9 偽彩色模擬（訓練 IR 上色 → BT.601 灰階；hotspot_clean 整組留出，門檻 0.5，GT 框）", "",
         "| 調色盤 | 轉回灰階後亮度的單調性（Spearman） | precision | recall | F1 | 判成 hotspot |", "|---|---|---|---|---|---|"]
    for name, cm in MAPS.items():
        tp = npred = npos = 0
        for fid, rgb, polys, y in data:
            f = module_feats(colorize(rgb, cm), polys)
            p = models[folds[fid]].predict_proba(np.array([[x[c] for c in FEATS] for x in f]))[:, 1] > 0.5
            tp += int((p & y).sum()); npred += int(p.sum()); npos += int(y.sum())
        P, R = tp / max(npred, 1), tp / max(npos, 1)
        mono = "1.000" if cm is None else f"{lum_monotonic(cm):.3f}"
        L.append(f"| {name} | {mono} | {P:.3f} | {R:.3f} | **{(2 * P * R / (P + R) if P + R else 0):.3f}** | {npred} |")
        print(L[-1], flush=True)
    (PROJ / "reports" / "exp_E9_pseudo.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
