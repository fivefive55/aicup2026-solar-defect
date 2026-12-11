"""11/26 二極體條帶型規則（外部資料觀察：Diode＝約 1/3 條帶整段變熱、峰值不高；訓練只有 G03 一片）。
每片模組透視校正成 60×36（長邊橫放），灰階（訓練＝原灰階；測試偽彩色＝BT.601），去掉邊框 2 像素後：
- 橫向三等分（上／中／下）與縱向三等分（左／中／右）各算段平均；
  strip = (最熱段 − 另兩段平均) ÷ 同張影像模組平均亮度的 MAD（跨模組尺度，對色表單調轉換穩定）
  step  = 最熱段和相鄰段交界處的平均落差 ÷ 段內梯度（階梯越清楚越大）
- 取橫／縱兩方向較大者。
驗證（訓練 IR，不靠 Public）：G03 熱點 vs 正常、其他熱點 vs 正常的 AUROC。
測試：偽彩色每片模組的分數 → results/strip_test.csv；看高分模組的亮度帶、和已選名單重疊。
  python tools/strip_rule.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from dino_sup import order  # noqa: E402

W, H = 60, 36


def rect(gray, q):
    q = np.array(q, np.float32)
    if len(q) != 4:
        q = cv2.boxPoints(cv2.minAreaRect(q))
    M = cv2.getPerspectiveTransform(order(q), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    return cv2.warpPerspective(gray.astype(np.float32), M, (W, H), flags=cv2.INTER_AREA)[2:-2, 2:-2]


def band_feats(a):
    out = {}
    for name, axis in (("h", 0), ("v", 1)):
        n = a.shape[axis]; cut = [0, n // 3, 2 * n // 3, n]
        segs = [a[cut[i]:cut[i + 1]] if axis == 0 else a[:, cut[i]:cut[i + 1]] for i in range(3)]
        mu = np.array([s.mean() for s in segs])
        j = int(mu.argmax()); others = np.delete(mu, j)
        diff = mu[j] - others.mean()
        prof = a.mean(axis=1 - axis)              # 沿該方向的剖面
        grad = np.abs(np.diff(prof))
        bounds = [b for b in (cut[1], cut[2]) if (j == 0 and b == cut[1]) or (j == 2 and b == cut[2]) or j == 1]
        edge = np.mean([np.abs(prof[min(b + 1, n - 1)] - prof[max(b - 2, 0)]) for b in bounds])
        inner = np.median(grad) + 1e-3
        out[name] = (diff, edge / inner)
    k = "h" if out["h"][0] >= out["v"][0] else "v"
    return out[k][0], out[k][1], a.mean()


def per_image(gray, quads):
    F = [band_feats(rect(gray, q)) for q in quads]
    D = pd.DataFrame(F, columns=["diff", "step", "mean"])
    mad = np.median(np.abs(D["mean"] - D["mean"].median())) + 1.0
    D["strip"] = D["diff"] / mad
    D["strip_step"] = D["strip"] * np.clip(D["step"] / 3, 0, 2)
    return D


def main():
    from sklearn.metrics import roc_auc_score
    grp = pd.read_csv(PROJ / "data" / "SolarDefectDataset_supplement" / "train_groups.csv")
    gm = dict(zip(grp.frame_id, grp.group))
    rows = []
    for f in sorted((PROJ / "data" / "9_16_train_set" / "train" / "IR" / "label").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        sh = [s for s in d["shapes"] if len(s["points"]) >= 3]
        if len(sh) < 3:
            continue
        g = np.asarray(Image.open(PROJ / "data" / "9_16_train_set" / "train" / "IR" / "image" / (f.stem + ".jpg")).convert("L"))
        D = per_image(g, [s["points"] for s in sh])
        D["hot"] = [s["label"] == "hotspot" for s in sh]; D["grp"] = gm.get(f.stem)
        rows.append(D)
    T = pd.concat(rows, ignore_index=True)
    for col in ("strip", "strip_step"):
        res = {}
        for gname in ("G03", "G02", "G04"):
            m = (T.hot & (T.grp == gname)) | ~T.hot
            res[gname] = round(roc_auc_score(T.hot[m], T[col][m]), 3)
        print(f"訓練 {col}：熱點 vs 全部正常 AUROC {res}；正常模組 {col} 的 p99 {T[col][~T.hot].quantile(0.99):.2f}，G03 熱點中位 {T[col][T.hot & (T.grp == 'G03')].median():.2f}")
    # 測試偽彩色
    v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
    R = pd.read_csv(PROJ / "results" / "v25_pc_rank.csv")
    out = []
    for k in sorted(R.key.unique()):
        rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB")).astype(np.float32)
        g = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        D = per_image(g, [o["points"] for o in v25[k]])
        D["key"] = k; D["idx"] = range(len(D)); out.append(D)
    S = pd.concat(out, ignore_index=True)
    S[["key", "idx", "strip", "strip_step"]].to_csv(PROJ / "results" / "strip_test.csv", index=False)
    S = S.merge(R[["key", "idx", "v25_hot"]], on=["key", "idx"]).merge(
        pd.read_csv(PROJ / "results" / "pc_rgb_feats.csv")[["key", "idx", "mean_pct"]], on=["key", "idx"], how="left")
    T.to_csv(PROJ / "results" / "strip_train.csv", index=False)
    wideT = T.groupby(T.index // 1).size()  # placeholder（保持簡單）
    for qq in (0.97, 0.98, 0.99):
        th = T["strip_step"][~T.hot].quantile(qq)
        fp = (T["strip_step"][~T.hot] > th).mean() * 1000
        rec3 = (T["strip_step"][T.hot & (T.grp == "G03")] > th).mean()
        n = (S.strip_step > th) & ~S.v25_hot.astype(bool)
        print(f"門檻＝訓練正常 p{int(qq * 100)}（{th:.2f}）：訓練正常誤報 {fp:.1f}/千片、G03 召回 {rec3:.2f}；測試 v25 沒選 {n.sum()} 片、{S[n].key.nunique()} 張、亮度中位 {S[n].mean_pct.median():.2f}")
    thr = T["strip_step"][~T.hot].quantile(0.99)
    hi = S[(S.strip_step > thr) & ~S.v25_hot.astype(bool)]
    print(f"測試偽彩色：strip_step > 訓練正常 p99（{thr:.2f}）且 v25 沒選的 {len(hi)} 片、{hi.key.nunique()} 張；亮度名次分布 {hi.mean_pct.describe()[['25%', '50%', '75%']].round(2).to_dict()}")
    A = set(map(tuple, pd.read_csv(PROJ / "results" / "p_dsupL_1_600.csv").values))
    print(f"  其中在 dsup 前 600 的 {sum((k, i) in A for k, i in zip(hi.key, hi.idx))} 片")


if __name__ == "__main__":
    main()
