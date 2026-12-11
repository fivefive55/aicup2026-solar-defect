"""偽彩色測試影像用的是哪種色表？BT.601 亮度和色表順序一不一致？（全自動統計，不看影像）

  python tools/palette_check.py   # → reports/palette_check.md

- 候選色表：OpenCV 內建的全部色表＋自製 ironbow。每張偽彩色影像抽 4,000 個非黑像素，
  對每個色表找最近的色表格（RGB 距離），平均距離最小的就是最像的色表。
- 一致性：在最像的色表上，像素的「色表位置」和 BT.601 亮度的 Spearman 相關；接近 1 = 亮度排序沒錯。
"""
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from pseudo_stress import ironbow_lut  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402

CV = {n[9:].lower(): getattr(cv2, n) for n in dir(cv2) if n.startswith("COLORMAP_")}


def luts():
    out = {"ironbow": ironbow_lut().astype(np.float32)}
    for n, c in CV.items():
        try:
            out[n] = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(1, -1), c)[0][:, ::-1].astype(np.float32)
        except cv2.error:
            pass
    return out


def main():
    L = luts()
    rng = np.random.default_rng(0)
    rows = []
    for p in sorted((PROJ / "data" / "9_30_test_set").rglob("*")):
        if "IR" not in p.parts or p.suffix.lower() not in (".jpg", ".png", ".jpeg"):
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"))
        if not is_pseudo_color(rgb):
            continue
        px = rgb.reshape(-1, 3)
        px = px[px.max(axis=1) > 8].astype(np.float32)
        px = px[rng.choice(len(px), min(4000, len(px)), replace=False)]
        best = None
        for n, lut in L.items():
            d = ((px[:, None, :] - lut[None]) ** 2).sum(-1)
            idx = d.argmin(1)
            err = float(np.sqrt(d[np.arange(len(px)), idx]).mean())
            if best is None or err < best[1]:
                best = (n, err, idx)
        lum = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
        rho = spearmanr(best[2], lum).correlation
        rows.append({"img": p.name, "palette": best[0], "err": best[1], "rho": rho})
    df = pd.DataFrame(rows)
    c = Counter(df.palette)
    out = ["# 偽彩色測試影像的色表（自動統計）", "", f"影像 {len(df)} 張", "",
           "| 最像的色表 | 張數 | 平均 RGB 距離 | 亮度和色表位置的 Spearman（中位數） |", "|---|---|---|---|"]
    for n, k in c.most_common():
        s = df[df.palette == n]
        out.append(f"| {n} | {k} | {s.err.mean():.1f} | {s.rho.median():.3f} |")
    out += ["", f"全部：距離中位數 {df.err.median():.1f}，Spearman < 0.9 的影像 {(df.rho < 0.9).sum()} 張"]
    df.to_csv(PROJ / "reports" / "palette_check.csv", index=False)
    (PROJ / "reports" / "palette_check.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
