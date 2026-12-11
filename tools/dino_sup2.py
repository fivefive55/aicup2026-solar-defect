"""dsup2（Fable 11/25 晚）：v53 的上色改成「測試實測」版本，並把廣角／近拍分開訓練。
- 經驗色表：200 張測試偽彩色的非黑像素，依 BT.601 亮度 Y 分 256 階取中位 RGB（空階線性內插）→ results/test_empirical_lut.npy。全自動，只用測試影像的顏色統計，沒有標註。
- 色調：訓練灰階（非黑像素）用名次對應到一張隨機測試影像的 Y 分位數（results/test_pseudo_lumq.npy），每張訓練影像做 NV 個版本（不同測試影像）。
- 解析度：訓練影像模組中位面積比測試大時，先 INTER_AREA 縮到測試模組大小再放大回原尺寸（近拍影像細節過多）。
- 特徵同 dino_sup（DINOv2-small CLS＋patch 平均，減同張中位數）。
  python tools/dino_sup2.py lut
  python tools/dino_sup2.py embed-train      → results/dsup2_train.npz（E, y, img, fold, ver, nmod）
  python tools/dino_sup2.py fit              → 折外 AUROC（全部／廣角／近拍）、results/dsup2_test.csv（p_all, p_wide, p_close）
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
from dino_sup import embed, rel  # noqa: E402

NV = 2
WIDE = 40  # 每張模組數 ≥40 算廣角（測試中位約 96）


def build_lut():
    keys = sorted(pd.read_csv(PROJ / "results" / "v25_pc_rank.csv").key.unique())
    rng = np.random.default_rng(0)
    px = []
    for k in keys:
        a = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
        v = a[a.max(2) > 8]
        px.append(v[rng.choice(len(v), min(30000, len(v)), replace=False)])
    px = np.concatenate(px).astype(np.float32)
    Y = np.clip(np.round(0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]), 0, 255).astype(int)
    lut = np.full((256, 3), np.nan, np.float32)
    for y in range(256):
        m = Y == y
        if m.sum() >= 20:
            lut[y] = np.median(px[m], 0)
    ok = ~np.isnan(lut[:, 0])
    for c in range(3):
        lut[:, c] = np.interp(np.arange(256), np.where(ok)[0], lut[ok, c])
    np.save(PROJ / "results" / "test_empirical_lut.npy", lut)
    for y in (0, 32, 64, 96, 128, 160, 192, 224, 255):
        print(y, lut[y].astype(int))


def test_module_area():
    v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
    keys = pd.read_csv(PROJ / "results" / "v25_pc_rank.csv").key.unique()
    ar = [cv2.contourArea(np.array(o["points"], np.float32)) for k in keys for o in v25[k]]
    return float(np.median(ar))


def colorize(rgb, polys, lut, q, tarea):
    from module_features import gray_of
    g = gray_of(rgb).astype(np.float32); nb = rgb.max(axis=2) > 8
    out = np.zeros_like(rgb)
    if nb.sum() > 50:
        r = g[nb].argsort().argsort() / max(nb.sum() - 1, 1)          # 名次 0–1
        yv = np.interp(r, np.linspace(0, 1, len(q)), q)
        Yimg = np.zeros(g.shape, np.float32); Yimg[nb] = yv
        out = lut[np.clip(np.round(Yimg), 0, 255).astype(int)].astype(np.uint8); out[~nb] = 0
    ma = np.median([cv2.contourArea(np.array(p, np.float32)) for p in polys])
    s = np.sqrt(tarea / max(ma, 1.0))
    if s < 0.9:
        h, w = out.shape[:2]
        small = cv2.resize(out, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return out


def main():
    cmd = sys.argv[1]
    if cmd == "lut":
        build_lut(); print("test module median area", test_module_area())
    elif cmd == "embed-train":
        from pseudo_stress import load_data
        lut = np.load(PROJ / "results" / "test_empirical_lut.npy")
        Q = np.load(PROJ / "results" / "test_pseudo_lumq.npy")
        tarea = test_module_area()
        rng = np.random.default_rng(1)
        E, y, img, fold, ver, nmod = [], [], [], [], [], []
        data = load_data()
        for t, (fid, k, rgb, polys, yy) in enumerate(data):
            for v in range(NV):
                q = Q[rng.integers(len(Q))]
                E.append(embed(colorize(rgb, polys, lut, q, tarea), polys))
                y.append(yy); img += [t * NV + v] * len(yy); fold += [int(k)] * len(yy); ver += [v] * len(yy); nmod += [len(yy)] * len(yy)
            if t % 50 == 0:
                print(f"{t}/{len(data)}", flush=True)
        np.savez(PROJ / "results" / "dsup2_train.npz", E=np.concatenate(E), y=np.concatenate(y), img=np.array(img),
                 fold=np.array(fold), ver=np.array(ver), nmod=np.array(nmod))
    elif cmd == "fit":
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, roc_auc_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        tr = np.load(PROJ / "results" / "dsup2_train.npz")
        X, y, fold, nmod, ver = rel(tr["E"], tr["img"]), tr["y"].astype(int), tr["fold"], tr["nmod"], tr["ver"]
        te = np.load(PROJ / "results" / "dsup_test.npz")
        Xt = rel(te["E"], te["img"])
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=3000, class_weight="balanced"))
        out = pd.DataFrame({"key": te["key"], "idx": te["idx"]})
        for name, sub in [("all", np.ones(len(y), bool)), ("wide", nmod >= WIDE), ("close", nmod < WIDE)]:
            oof = np.full(len(y), np.nan)
            for f in np.unique(fold):
                m = fold == f
                if y[sub & ~m].sum() >= 5:
                    oof[m] = mk().fit(X[sub & ~m], y[sub & ~m]).decision_function(X[m])
            ev = (ver == 0) & ~np.isnan(oof)   # 只評第 0 版，避免同張兩版重複計
            print(f"{name}: 訓練片 {sub.sum()} 熱點 {y[sub].sum()} | 折外（評全部訓練片）AUROC {roc_auc_score(y[ev], oof[ev]):.3f} AP {average_precision_score(y[ev], oof[ev]):.3f}"
                  f" | 廣角內 AUROC {roc_auc_score(y[ev & (nmod >= WIDE)], oof[ev & (nmod >= WIDE)]):.3f}")
            out[f"p_{name}"] = mk().fit(X[sub], y[sub]).decision_function(Xt)
        out.to_csv(PROJ / "results" / "dsup2_test.csv", index=False)
        print("→ results/dsup2_test.csv")


if __name__ == "__main__":
    main()
