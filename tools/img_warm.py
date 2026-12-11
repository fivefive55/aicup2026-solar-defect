"""每張偽彩色測試影像：模組中位數亮度的分布是不是「兩群」（一群明顯偏熱）——檢查熱點是不是集中在某些影像、成群出現。
只算數字。輸出 results/img_warm.csv：每張影像的模組數、v25 片數、偏熱模組比例（中位數 > 影像模組中位數的中位數 + 3×MAD）、雙峰程度（Otsu 分群後兩群距離／標準差）。
同時算訓練 IR（灰階，有標註）的同樣統計，看有熱點的影像是不是偏熱比例高。
  python tools/img_warm.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "pack5080"))
from aug_qm import bt601  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402


def stats(lum, nb, polys):
    meds = []
    for p in polys:
        m = np.zeros(lum.shape, np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
        m = (m > 0) & nb
        meds.append(np.median(lum[m]) if m.sum() > 5 else np.nan)
    meds = np.array(meds)
    ok = ~np.isnan(meds)
    v = meds[ok]
    c, mad = np.median(v), np.median(np.abs(v - np.median(v))) + 1e-6
    warm = (meds > c + 3 * mad)
    # Otsu 分兩群
    vs = np.sort(v); best = (0, None)
    for t in range(2, len(vs) - 1):
        a, b = vs[:t], vs[t:]
        sep = (b.mean() - a.mean()) / (vs.std() + 1e-6) * np.sqrt(len(a) * len(b)) / len(vs)
        if sep > best[0]:
            best = (sep, t)
    return warm, float(np.mean(warm[ok])), best[0], meds, c, mad


def main():
    d = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
    rows = []
    for k, objs in d.items():
        if "/IR/" not in k or not objs:
            continue
        rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
        if not is_pseudo_color(rgb):
            continue
        idx = [i for i, o in enumerate(objs) if o["label"] in ("hotspot", "solar_panel")]
        warm, wf, bim, meds, c, mad = stats(bt601(rgb.astype(np.float32)), rgb.max(axis=2) > 8, [objs[i]["points"] for i in idx])
        hot = np.array([objs[i]["label"] == "hotspot" for i in idx])
        rows.append({"key": k, "n": len(idx), "v25": int(hot.sum()), "warm_frac": wf, "bimodal": bim,
                     "v25_in_warm": int((hot & warm).sum()), "n_warm": int(warm.sum())})
    T = pd.DataFrame(rows)
    T.to_csv(PROJ / "results" / "img_warm.csv", index=False)
    print("測試偽彩色：偏熱模組比例 分位數 10/50/90/99%：", np.percentile(T.warm_frac, [10, 50, 90, 99]).round(3))
    print("  偏熱比例 ≥ 10% 的影像", int((T.warm_frac >= .1).sum()), "張；≥ 20%", int((T.warm_frac >= .2).sum()),
          "；偏熱模組總數", int(T.n_warm.sum()), "，其中 v25 已選", int(T.v25_in_warm.sum()))
    # 訓練對照
    TR = PROJ / "data" / "9_16_train_set" / "train" / "IR"
    R = []
    for f in sorted((TR / "label").glob("*.json")):
        sh = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        if len(sh) < 5:
            continue
        rgb = np.asarray(Image.open(TR / "image" / f"{f.stem}.jpg").convert("RGB"))
        warm, wf, bim, *_ = stats(bt601(rgb.astype(np.float32)), rgb.max(axis=2) > 8, [s["points"] for s in sh])
        y = np.array([s["label"] == "hotspot" for s in sh])
        R.append({"hot": int(y.sum()), "n": len(sh), "warm_frac": wf, "hot_in_warm": int((y & warm).sum()), "n_warm": int(warm.sum())})
    R = pd.DataFrame(R)
    print("訓練灰階：偏熱比例 分位數 10/50/90/99%：", np.percentile(R.warm_frac, [10, 50, 90, 99]).round(3))
    print("  偏熱模組裡是熱點的比例", round(R.hot_in_warm.sum() / max(R.n_warm.sum(), 1), 3), "（全部熱點比例", round(R.hot.sum() / R.n.sum(), 3), "）")
    print("  熱點裡落在偏熱模組的比例", round(R.hot_in_warm.sum() / max(R.hot.sum(), 1), 3))


if __name__ == "__main__":
    main()
