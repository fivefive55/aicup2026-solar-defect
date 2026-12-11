"""假說檢查：測試偽彩色的熱點 ≈ 模組裡有「白色飽和小亮塊」？
每片偽彩色模組算：飽和像素比例（反推色表位置 ≥ T）、最大飽和連通塊佔模組面積、最大塊的像素數。
看依這些分數取前 4% 和 v25 偽彩色 hotspot 的重疊，以及各分數之間的關係。只算數字，不看影像。
  python tools/sat_blob.py --src submissions/solar_v25_topk4.json
輸出表 results/sat_blob.csv（key, idx, v25 是否 hotspot, 各分數）。
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import is_pseudo_color  # noqa: E402
from self_train_test import invert_auto  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--t", type=int, default=250)
    a = ap.parse_args()
    d = json.loads(Path(a.src).read_text(encoding="utf-8"))
    rows = []
    for k, objs in d.items():
        if "/IR/" not in k or not objs:
            continue
        rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
        if not is_pseudo_color(rgb):
            continue
        g = invert_auto(rgb)[..., 0]
        satm = (g >= a.t).astype(np.uint8)
        H, W = g.shape
        for i, o in enumerate(objs):
            if o["label"] not in ("hotspot", "solar_panel"):
                continue
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round(np.asarray(o["points"])).astype(np.int32)], 1)
            area = int(m.sum())
            if area < 10:
                rows.append((k, i, int(o["label"] == "hotspot"), 0.0, 0.0, 0, 0.0)); continue
            s = satm & m
            frac = float(s.sum()) / area
            n, lab, st, _ = cv2.connectedComponentsWithStats(s, connectivity=8)
            big = int(st[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0
            mean = float(g[m > 0].mean())
            rows.append((k, i, int(o["label"] == "hotspot"), frac, big / area, big, mean))
    R = np.array([r[2:] for r in rows], dtype=np.float64)
    hot = R[:, 0] > 0
    n4 = int(round(len(R) * 0.04))
    print(f"偽彩色模組 {len(R)} 片，v25 hotspot {int(hot.sum())}；有任何飽和像素的模組 {np.mean(R[:, 1] > 0):.2f}")
    for c, name in ((1, "飽和比例"), (2, "最大塊／面積"), (3, "最大塊像素數"), (4, "平均色表位置")):
        top = np.zeros(len(R), bool); top[np.argsort(-R[:, c])[:n4]] = True
        print(f"  依 {name} 取前 4%（{n4} 片）：和 v25 重疊 {int((top & hot).sum())}（{(top & hot).sum() / n4:.2f}）；"
              f"v25 hotspot 的中位數 {np.median(R[hot, c]):.3f}、其他 {np.median(R[~hot, c]):.3f}")
    with open(PROJ / "results" / "sat_blob.csv", "w", encoding="utf-8") as f:
        f.write("key,idx,v25hot,satfrac,bigfrac,bigpx,meanidx\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")


if __name__ == "__main__":
    main()
