"""熱點長什麼樣（訓練 IR 灰階，GT 標註）＋ 照測試偽彩色的上色方式模擬後還剩什麼。
每片模組的特徵（都是「同張影像內」的相對量）：
  mean_pct／p99_pct／con_pct：平均、p99、內部對比（p99 − 中位數）在同張影像各模組間的百分位
  d_mean、d_p99：比同張影像模組平均的中位數高多少（灰階單位）
  hotfrac：像素超過「同張影像全部模組像素 p99」的比例；blob：最大這種連通塊／模組面積
  band：沿長邊切三段，最熱段和最冷段平均的差（看是不是一整段／一串發熱）
測試式上色：每張影像 p2 → 96、p(100−s) → 255（s% 像素飽和，超過截斷），s = 7（測試中位數）和 14（測試 90% 分位）。
看熱點和正常模組在上色後：飽和比例、整片飽和（≥ 0.358，v31 的門檻）的比例、內部對比還分不分得開（AUC）。
  python tools/hotspot_profile.py   → reports/hotspot_profile.md
"""
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

PROJ = Path(__file__).resolve().parent.parent
TR = PROJ / "data" / "9_16_train_set" / "train" / "IR"


def group_of(reason):
    if re.search(r"旁路|二極體|電池串|整串|串列", reason):
        return "串／旁路"
    if re.search(r"模組板.{0,3}(破|裂|龜)|破損|破裂|龜裂", reason):
        return "板破裂"
    return "隱裂／電性"


def feats(g, nb, polys, sat_s=None):
    if sat_s is not None:
        v = g[nb]
        lo, hi = np.percentile(v, [2, 100 - sat_s])
        g = np.clip(96 + (g - lo) * (255 - 96) / max(hi - lo, 1.0), 0, 255)
    H, W = g.shape
    masks = []
    for p in polys:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        masks.append((m > 0) & nb)
    allpix = np.concatenate([g[m] for m in masks if m.sum() > 5])
    thr = np.percentile(allpix, 99)
    out = []
    for p, m in zip(polys, masks):
        if m.sum() < 20:
            out.append(None); continue
        v = g[m]
        hot = (g >= thr) & m
        n, lab, st, _ = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
        big = st[1:, cv2.CC_STAT_AREA].max() / m.sum() if n > 1 else 0.0
        # 沿長邊切三段
        rect = cv2.minAreaRect(p.astype(np.float32))
        ang = np.deg2rad(rect[2] + (90 if rect[1][0] < rect[1][1] else 0))
        ys, xs = np.nonzero(m)
        t = (xs - rect[0][0]) * np.cos(ang) + (ys - rect[0][1]) * np.sin(ang)
        q = np.percentile(t, [33.3, 66.7])
        bands = [g[ys[s], xs[s]].mean() for s in (t < q[0], (t >= q[0]) & (t < q[1]), t >= q[1]) if s.sum() > 3]
        out.append({"mean": v.mean(), "p99": np.percentile(v, 99), "con": np.percentile(v, 99) - np.median(v),
                    "hotfrac": float(hot.sum() / m.sum()), "blob": float(big),
                    "band": (max(bands) - min(bands)) if len(bands) == 3 else 0.0,
                    "sat": float((v >= 250).mean()) if sat_s is not None else 0.0})
    ok = [o for o in out if o]
    med = np.median([o["mean"] for o in ok]); med99 = np.median([o["p99"] for o in ok])
    for o in ok:
        for c in ("mean", "p99", "con"):
            o[c + "_pct"] = float(np.mean([x[c] < o[c] for x in ok]))
        o["d_mean"] = o["mean"] - med; o["d_p99"] = o["p99"] - med99
    return out


def main():
    rows = []   # (群組 or 'normal', 原始 feats, s7 feats, s14 feats)
    for f in sorted((TR / "label").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        sh = [s for s in d["shapes"] if len(s["points"]) >= 3]
        if not any(s["label"] == "hotspot" for s in sh):
            continue                     # 只看有熱點的影像（同張內比較才有意義）
        rgb = np.asarray(Image.open(TR / "image" / f"{f.stem}.jpg").convert("RGB"))
        g = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
        nb = rgb.max(axis=2) > 8
        polys = [np.asarray(s["points"], np.float32) for s in sh]
        F0, F7, F14 = feats(g, nb, polys), feats(g, nb, polys, 7), feats(g, nb, polys, 14)
        for s, a, b, c in zip(sh, F0, F7, F14):
            if a is None:
                continue
            grp = group_of(s.get("reason", "")) if s["label"] == "hotspot" else "正常"
            rows.append((grp, a, b, c))
    grps = ["板破裂", "隱裂／電性", "串／旁路"]
    L = ["# 熱點特徵（訓練 IR 灰階，有熱點的影像，同張內比較）", ""]
    cnt = {g: sum(r[0] == g for r in rows) for g in grps + ["正常"]}
    L.append("模組數：" + "、".join(f"{g} {n}" for g, n in cnt.items()))
    L += ["", "## 原始灰階：中位數（熱點各群 vs 正常）", "",
          "| 特徵 | " + " | ".join(grps) + " | 正常 | AUC（全部熱點 vs 正常） |", "|---" * (len(grps) + 3) + "|"]
    y = np.array([r[0] != "正常" for r in rows])
    for c in ("mean_pct", "p99_pct", "con_pct", "d_mean", "d_p99", "hotfrac", "blob", "band"):
        v = np.array([r[1][c] for r in rows])
        L.append(f"| {c} | " + " | ".join(f"{np.median(v[[r[0] == g for r in rows]]):.2f}" for g in grps + ["正常"])
                 + f" | {roc_auc_score(y, v):.3f} |")
    for k, s in ((2, 7), (3, 14)):
        L += ["", f"## 測試式上色（p2 → 96、{s}% 飽和）", "",
              "| 特徵 | " + " | ".join(grps) + " | 正常 | AUC |", "|---" * (len(grps) + 3) + "|"]
        for c in ("mean_pct", "p99_pct", "con_pct", "d_p99", "hotfrac", "blob", "band", "sat"):
            v = np.array([r[k][c] for r in rows])
            L.append(f"| {c} | " + " | ".join(f"{np.median(v[[r[0] == g for r in rows]]):.2f}" for g in grps + ["正常"])
                     + f" | {roc_auc_score(y, v):.3f} |")
        sat = np.array([r[k]["sat"] for r in rows])
        whole = sat >= 0.358
        L.append("")
        L.append(f"整片飽和（≥ 0.358）的比例：熱點 {whole[y].mean():.3f}、正常 {whole[~y].mean():.3f}；"
                 f"整片飽和的模組裡熱點佔 {y[whole].mean() if whole.any() else 0:.3f}（這些影像熱點比例 {y.mean():.3f}）")
    (PROJ / "reports" / "hotspot_profile.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
