"""11/28 重新思考灰階熱點（Fable＋實驗室 Opus 從頭想的假設）：只用程式算的特徵。
1) 訓練端免上傳檢查（H2 圖內相對、H3 畫面中央、H4 最暗）：有 GT 熱點的訓練灰階影像裡，熱點模組在該張的名次。
2) 測試灰階每張分到最像的訓練組（影像層級統計，同 shift_analysis.py 的做法），每片模組算圖內特徵 → results/gray_scene_test.csv
  python tools/gray_scene.py
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from module_features import gray_of  # noqa: E402


def mod_feats(g, polys):
    H, W = g.shape
    rows = []
    for q in polys:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.asarray(q, np.int32)], 1)
        v = g[m > 0].astype(np.float32)
        if v.size == 0:
            v = np.zeros(1, np.float32)
        M = cv2.moments(m, binaryImage=True)
        cx, cy = (M["m10"] / M["m00"], M["m01"] / M["m00"]) if M["m00"] else (W / 2, H / 2)
        rows.append({"mean": float(v.mean()), "p99": float(np.percentile(v, 99)), "std": float(v.std()),
                     "area": float(m.sum()) / (H * W), "cdist": float(np.hypot((cx - W / 2) / W, (cy - H / 2) / H))})
    df = pd.DataFrame(rows)
    if len(df):
        med = df["mean"].median(); mad = (df["mean"] - med).abs().median() + 1e-3
        df["z"] = (df["mean"] - med) / mad
        df["spot"] = df["p99"] - df["mean"]
        for c in ("z", "spot", "std"):
            df[f"r_{c}"] = df[c].rank(ascending=False, method="first")   # 1 = 最高
        df["r_dark"] = df["mean"].rank(ascending=True, method="first")
        df["r_center"] = df["cdist"].rank(ascending=True, method="first")
    return df


def img_stats(rgb, g, df):
    nb = rgb.max(axis=2) > 8
    return [np.log1p(len(df)), np.log(df["area"].median() + 1e-6) if len(df) else -14, float(g[nb].mean()), float(g[nb].std())]


groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(PROJ / "data" / "folds.csv", encoding="utf-8"))}
tr = PROJ / "data" / "9_16_train_set" / "train" / "IR"
X, G, hot_rank = [], [], []
for fid, grp in sorted(groups.items()):
    d = json.loads((tr / "label" / f"{fid}.json").read_text(encoding="utf-8"))
    sh = [s for s in d["shapes"] if len(s["points"]) >= 3]
    rgb = np.asarray(Image.open(tr / "image" / f"{fid}.jpg").convert("RGB")); g = gray_of(rgb)
    df = mod_feats(g, [s["points"] for s in sh])
    X.append(img_stats(rgb, g, df)); G.append(grp)
    for j, s in enumerate(sh):
        if s["label"] == "hotspot":
            r = df.iloc[j]
            hot_rank.append({"grp": grp, "n": len(df), **{c: r[c] for c in ("r_z", "r_spot", "r_std", "r_dark", "r_center", "z")}})
H = pd.DataFrame(hot_rank)
print("== 訓練 GT 熱點在該張影像的名次（1＝第一名）")
for grp, sub in H.groupby("grp"):
    print(f"{grp} n={len(sub)} 模組中位 {sub.n.median():.0f}｜z 第1名 {(sub.r_z == 1).mean():.2f} 前3 {(sub.r_z <= 3).mean():.2f}｜"
          f"spot 第1 {(sub.r_spot == 1).mean():.2f}｜std 第1 {(sub.r_std == 1).mean():.2f}｜最暗第1 {(sub.r_dark == 1).mean():.2f}｜"
          f"最近中心第1 {(sub.r_center == 1).mean():.2f} 前3 {(sub.r_center <= 3).mean():.2f}｜z 中位 {sub.z.median():.1f}")

X = np.array(X); mu, sd = X.mean(0), X.std(0) + 1e-6
cent = {k: ((X[[i for i, x in enumerate(G) if x == k]] - mu) / sd).mean(0) for k in sorted(set(G))}

full = pd.read_csv(PROJ / "results" / "dsup_gray_test.csv")
v53 = json.loads((PROJ / "submissions" / "solar_v53_dsup.json").read_text(encoding="utf-8"))
out = []
for k in sorted(set(full.key)):
    rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB")); g = gray_of(rgb)
    df = mod_feats(g, [o["points"] for o in v53[k]])
    x = (np.array(img_stats(rgb, g, df)) - mu) / sd
    near = min(cent, key=lambda c: np.sum((cent[c] - x) ** 2))
    df.insert(0, "idx", range(len(df))); df.insert(0, "key", k); df["grp"] = near; df["n_mod"] = len(df)
    out.append(df)
T = pd.concat(out, ignore_index=True)
T.to_csv(PROJ / "results" / "gray_scene_test.csv", index=False)
print("== 測試灰階最像的訓練組（張數／模組數）")
img = T.drop_duplicates("key")
for grp, c in Counter(img.grp).most_common():
    print(f"  {grp}: {c} 張、{(T.grp == grp).sum()} 片")
print(f"→ results/gray_scene_test.csv（{len(T)} 片、{T.key.nunique()} 張）")
