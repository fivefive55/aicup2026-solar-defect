"""每片模組的 IR 特徵（判斷是不是 hotspot 用）。GT 框和模型預測的框都能用。

  python tools/module_features.py          # 全部訓練 IR 的 GT 模組 → reports/ir_module_features.csv

- 只用「和同一張影像其他模組比」的相對特徵，不用絕對亮度：不同場景、相機、偽彩色轉灰階後，
  絕對亮度會變，但「這片比旁邊的熱」不太會變。
- 依據：IR 熱點判斷用模組間溫差（IEA-PVPS T13-10 的做法：和同陣列的參考模組比）。
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
TRAIN = PROJ / "data" / "9_16_train_set" / "train"
# 分類器用的特徵。log_n（模組數）、relarea（相對面積）也會算，但不用：它們會認出場景，
# 整組留出時 G02（大型陣列）的召回率從 0.95 掉到 0.21（E6 特徵比較）。
FEATS = ["z_mean", "z_p99", "z_max", "d_mean", "d_p99", "d_max", "contrast", "z_contrast",
         "hot20", "hot40", "hotrel", "rank_mean", "rank_p99", "in_std_rel"]
# 場景版（E12）：再加會認出場景的特徵。整組留出不利，但測試影像看起來是訓練過的場景（E11）。
SCENE_FEATS = FEATS + ["log_n", "relarea", "img_mean", "img_std", "img_cover"]
# 偽彩色分支（E15）：不用絕對亮度差（d_*、contrast、hot20、hot40），改用排名、整張分位距正規化、飽和比例
ROBUST_FEATS = ["z_mean", "z_p99", "z_max", "z_contrast", "hotrel", "rank_mean", "rank_p99", "rank_p50", "in_std_rel",
                "n_mean", "n_p90", "n_p50", "sat", "sat_rel", "rank_sat", "top5", "top5_rel"]
# E25（11/23 四家共識）：鄰近模組、空間去趨勢、模組內熱區形狀。尺度一律用整張分位距 rngv，偽彩色也能用。
NBR_FEATS = ["nb_d_mean", "nb_d_p90", "nb_z", "nb_rank", "nb_hotfrac", "pl_res_mean", "pl_res_p90",
             "hc_frac", "hc_big", "hc_n", "band_rng", "top5ge"]
NB_K = 6


def gray_of(rgb):
    """和 5080 預測一樣：偽彩色用 BT.601 轉灰階；灰階影像三個通道一樣，結果相同。"""
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def robust(v):
    v = np.asarray(v, np.float64)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med))) * 1.4826 if len(v) > 2 else 0.0
    return med, mad


def module_feats(rgb, polys):
    """polys：這張 IR 影像裡每片模組的多邊形（點的 list）。回傳每片一個特徵 dict（順序同 polys）。"""
    gray = gray_of(rgb)
    nonblack = rgb.max(axis=2) > 8
    H, W = gray.shape
    st = []
    for p in polys:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(p, np.float32)).astype(np.int32)], 1)
        m = m.astype(bool) & nonblack
        v = gray[m]
        if len(v) < 10:
            v = np.zeros(10, np.float32)
        ys, xs = np.nonzero(m)
        if len(xs) < 10:
            ys = xs = np.zeros(10, np.float32)
        st.append({"mean": float(v.mean()), "p50": float(np.median(v)), "p99": float(np.percentile(v, 99)),
                   "max": float(v.max()), "std": float(v.std()), "area": float(m.sum()), "v": v,
                   "cx": float(xs.mean()), "cy": float(ys.mean()), "xs": xs, "ys": ys})
    mean_med, mean_mad = robust([s["mean"] for s in st])
    p99_med, p99_mad = robust([s["p99"] for s in st])
    max_med, max_mad = robust([s["max"] for s in st])
    con = [s["p99"] - s["p50"] for s in st]
    con_med, con_mad = robust(con)
    std_med, _ = robust([s["std"] for s in st])
    area_med, _ = robust([s["area"] for s in st])
    means = np.array([s["mean"] for s in st])
    p99s = np.array([s["p99"] for s in st])
    nbv = gray[nonblack] if nonblack.any() else np.zeros(1, np.float32)
    img = {"img_mean": float(nbv.mean()), "img_std": float(nbv.std()), "img_cover": float(nonblack.mean())}
    # E15：不怕亮度尺度和高溫端飽和的特徵（偽彩色分支用）。尺度用整張模組像素的分位距，飽和用「接近整張最亮」的像素比例
    allv = np.concatenate([s["v"] for s in st])
    q10, q95, q995 = np.percentile(allv, [10, 95, 99.5])
    rngv = max(q995 - q10, 1.0)
    sat_t = q995 - 1.0
    p90s = np.array([float(np.percentile(s["v"], 90)) for s in st])
    p50s = np.array([s["p50"] for s in st])
    sat = np.array([float((s["v"] >= sat_t).mean()) for s in st])
    top5 = np.array([float((s["v"] > q95).mean()) for s in st])
    p90_med, p50_med = float(np.median(p90s)), float(np.median(p50s))
    sat_med, top5_med = float(np.median(sat)), float(np.median(top5))
    nb = _nbr_shape(st, means, p90s, rngv, q95, mean_med, mean_mad)
    out = []
    for i, (s, c) in enumerate(zip(st, con)):
        v = s["v"]
        out.append({
            "z_mean": (s["mean"] - mean_med) / (mean_mad + 2.0),
            "z_p99": (s["p99"] - p99_med) / (p99_mad + 2.0),
            "z_max": (s["max"] - max_med) / (max_mad + 2.0),
            "d_mean": s["mean"] - mean_med, "d_p99": s["p99"] - p99_med, "d_max": s["max"] - max_med,
            "contrast": c, "z_contrast": (c - con_med) / (con_mad + 2.0),
            "hot20": float((v > mean_med + 20).mean()), "hot40": float((v > mean_med + 40).mean()),
            "hotrel": float((v > (s["p50"] + s["p99"]) / 2).mean()),
            "rank_mean": float((means < s["mean"]).mean()), "rank_p99": float((p99s < s["p99"]).mean()),
            "in_std_rel": s["std"] / (std_med + 1.0),
            "log_n": float(np.log(len(st))), "relarea": s["area"] / (area_med + 1.0), **img,
            "n_mean": (s["mean"] - mean_med) / rngv, "n_p90": (p90s[i] - p90_med) / rngv,
            "n_p50": (p50s[i] - p50_med) / rngv,
            "sat": sat[i], "sat_rel": sat[i] - sat_med, "rank_sat": float((sat < sat[i]).mean()),
            "top5": top5[i], "top5_rel": top5[i] - top5_med, "rank_p50": float((p50s < p50s[i]).mean()),
            **nb[i],
        })
    return out


def _nbr_shape(st, means, p90s, rngv, q95, mean_med, mean_mad):
    """E25 特徵：
    - 鄰近：中心距離最近的 NB_K 片（不含自己）的中位數／MAD，和它們比（整串偏熱時，整張中位數抓不到）。
    - 去趨勢：模組平均值對 (cx, cy) 做穩健平面擬合（兩次加權最小平方），看殘差（測試偽彩色空間梯度 R² 0.21）。
    - 形狀：模組內 > 中位數 + 0.15×rngv 的熱像素，最大連通塊佔模組比例、塊數；沿模組長軸分三段的平均值差（旁路二極體的長條）。
    - top5ge：用 >= 的 top5（溫度上限時 > q95 會全變 0）。"""
    n = len(st)
    cxy = np.array([[s["cx"], s["cy"]] for s in st])
    z1 = (means - mean_med) / (mean_mad + 2.0)
    # 平面
    A = np.c_[np.ones(n), cxy]
    w = np.ones(n)
    coef = np.zeros(3)
    if n >= 4:
        for _ in range(3):
            coef = np.linalg.lstsq(A * w[:, None], means * w, rcond=None)[0]
            r = means - A @ coef
            s_ = np.median(np.abs(r)) * 1.4826 + 1e-6
            w = 1.0 / np.maximum(1.0, np.abs(r) / (1.5 * s_))
        res_m = means - A @ coef
        coef90 = np.linalg.lstsq(A * w[:, None], p90s * w, rcond=None)[0]
        res_9 = p90s - A @ coef90
    else:
        res_m, res_9 = means - np.median(means), p90s - np.median(p90s)
    out = []
    for i, s in enumerate(st):
        if n > 1:
            d = np.hypot(*(cxy - cxy[i]).T)
            d[i] = np.inf
            idx = np.argsort(d)[:min(NB_K, n - 1)]
            nm, np9 = means[idx], p90s[idx]
            med, mad = robust(nm)
            f = {"nb_d_mean": (s["mean"] - med) / rngv, "nb_d_p90": (p90s[i] - float(np.median(np9))) / rngv,
                 "nb_z": (s["mean"] - med) / (mad + 2.0), "nb_rank": float((nm < s["mean"]).mean()),
                 "nb_hotfrac": float((z1[idx] > 1.0).mean())}
        else:
            f = {"nb_d_mean": 0.0, "nb_d_p90": 0.0, "nb_z": 0.0, "nb_rank": 0.5, "nb_hotfrac": 0.0}
        f["pl_res_mean"] = float(res_m[i] / rngv)
        f["pl_res_p90"] = float(res_9[i] / rngv)
        v, xs, ys = s["v"], s["xs"], s["ys"]
        f["top5ge"] = float((v >= q95).mean())
        hot = v > s["p50"] + 0.15 * rngv
        f["hc_frac"], f["hc_big"], f["hc_n"], f["band_rng"] = float(hot.mean()), 0.0, 0.0, 0.0
        if len(xs) == len(v) and len(v) >= 30:
            x0, y0 = xs.min(), ys.min()
            if hot.any():
                mk = np.zeros((ys.max() - y0 + 1, xs.max() - x0 + 1), np.uint8)
                mk[ys[hot] - y0, xs[hot] - x0] = 1
                k, lab, stats, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
                if k > 1:
                    f["hc_big"] = float(stats[1:, cv2.CC_STAT_AREA].max() / len(v))
                    f["hc_n"] = float(np.log1p(k - 1))
            P = np.c_[xs - xs.mean(), ys - ys.mean()].astype(np.float64)
            ev, evec = np.linalg.eigh(P.T @ P)
            t = P @ evec[:, -1]
            cut = np.quantile(t, [1 / 3, 2 / 3])
            b = [v[t <= cut[0]], v[(t > cut[0]) & (t <= cut[1])], v[t > cut[1]]]
            bm = [x.mean() for x in b if len(x)]
            f["band_rng"] = float((max(bm) - min(bm)) / rngv) if bm else 0.0
        out.append(f)
    return out


def main():
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        folds = {r["frame_id"]: r for r in csv.DictReader(fh)}
    rows = []
    for fid in sorted(folds):
        d = json.loads((TRAIN / "IR" / "label" / f"{fid}.json").read_text(encoding="utf-8"))
        shapes = [s for s in d["shapes"] if len(s["points"]) >= 3]
        if not shapes:
            continue
        rgb = np.asarray(Image.open(TRAIN / "IR" / "image" / f"{fid}.jpg").convert("RGB"))
        for i, (s, f) in enumerate(zip(shapes, module_feats(rgb, [s["points"] for s in shapes]))):
            rows.append({"frame_id": fid, "idx": i, "group": folds[fid]["group"], "fold": folds[fid]["fold"],
                         "y": int(s["label"] == "hotspot"), **f})
    dst = PROJ / "reports" / "ir_module_features.csv"
    with open(dst, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} 片模組（hotspot {sum(r['y'] for r in rows)}）→ {dst}")


if __name__ == "__main__":
    main()
