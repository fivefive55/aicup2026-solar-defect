"""11/26 使用者提議「測試影像變灰階」：測試偽彩色用經驗色表做 RGB 最近點反推（色表位置 0–255），
再用灰階訓練影像（不上色）訓練的 DINOv2 分類器排序。灰階轉 3 通道後嵌入（同 dino_sup 的裁切、減同張中位數、LR）。
版本：
- G0：測試 BT.601 灰階；訓練灰階 p2–p98 拉滿（對照）
- G1：測試 RGB 反推灰階；訓練灰階 p2–p98 拉滿
- G2：測試 RGB 反推灰階；訓練灰階名次對應到隨機一張「測試反推灰階」的分位數（模擬拉對比＋截斷），NV=2
  python tools/dino_gray.py invert       → 反推品質檢查、results/test_inv_lumq.npy（每張反推灰階的 0–1000 分位數）
  python tools/dino_gray.py embed-test   → results/dgray_test_{bt,inv}.npz
  python tools/dino_gray.py embed-train  → results/dgray_train_{str,qm}.npz
  python tools/dino_gray.py fit          → results/dgray_test.csv（g0, g1, g2）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from dino_sup import embed, rel  # noqa: E402

R = PROJ / "results"
LUT = np.load(R / "test_empirical_lut.npy").astype(np.float32)   # 256×3


def invert(rgb):
    """每個非黑像素對到經驗色表最近的索引（RGB 歐氏距離）；黑色（框外）保持 0。"""
    a = rgb.reshape(-1, 3).astype(np.float32)
    nb = a.max(1) > 8
    out = np.zeros(len(a), np.float32)
    v = a[nb]
    # 分批算距離
    idx = np.empty(len(v), np.int32)
    for s in range(0, len(v), 200000):
        d = ((v[s:s + 200000, None, :] - LUT[None]) ** 2).sum(2)
        idx[s:s + 200000] = d.argmin(1)
    out[nb] = idx
    return out.reshape(rgb.shape[:2]), nb.reshape(rgb.shape[:2])


def bt601(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def to3(g):
    g = np.clip(np.round(g), 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, 2)


def stretch(g, nb):
    if nb.sum() > 50:
        lo, hi = np.percentile(g[nb], [2, 98])
        g = (g - lo) * 255.0 / max(hi - lo, 1.0)
    g = np.where(nb, g, 0)
    return g


def qmap(g, nb, q):
    out = np.zeros_like(g, dtype=np.float32)
    if nb.sum() > 50:
        r = g[nb].argsort().argsort() / max(nb.sum() - 1, 1)
        out[nb] = np.interp(r, np.linspace(0, 1, len(q)), q)
    return out


def test_keys():
    return sorted(pd.read_csv(R / "v25_pc_rank.csv").key.unique())


def main():
    cmd = sys.argv[1]
    if cmd == "invert":
        from scipy.stats import spearmanr
        Q, errs, rhos, spread = [], [], [], []
        for k in test_keys():
            rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
            g, nb = invert(rgb)
            Q.append(np.percentile(g[nb], np.linspace(0, 100, 1001)))
            rec = LUT[g[nb].astype(int)]
            errs.append(float(np.sqrt(((rec - rgb[nb]) ** 2).sum(1)).mean()))
            y = bt601(rgb)[nb]
            sub = np.random.default_rng(0).choice(nb.sum(), min(20000, nb.sum()), replace=False)
            rhos.append(spearmanr(g[nb][sub], y[sub]).correlation)
            top = y >= np.percentile(y, 80)   # 亮的那段：反推灰階的分散程度 vs BT.601
            spread.append((np.std(g[nb][top]) / max(np.std(g[nb]), 1e-6), np.std(y[top]) / max(np.std(y), 1e-6)))
        np.save(R / "test_inv_lumq.npy", np.array(Q, np.float32))
        sp = np.array(spread)
        print(f"反推再上色 RGB 誤差中位 {np.median(errs):.1f}（p90 {np.percentile(errs, 90):.1f}）；和 BT.601 Spearman 中位 {np.median(rhos):.3f}（最小 {np.min(rhos):.3f}）")
        print(f"最亮 20% 的相對分散：反推 {np.median(sp[:, 0]):.3f}、BT.601 {np.median(sp[:, 1]):.3f}（反推較大＝亮段分得比較開）")
    elif cmd == "embed-test":
        v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
        out = {"bt": ([], []), "inv": ([], [])}
        kk, ii, img = [], [], []
        for t, k in enumerate(test_keys()):
            rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
            polys = [o["points"] for o in v25[k]]
            g, nb = invert(rgb)
            b = np.where(nb, bt601(rgb), 0)
            out["inv"][0].append(embed(to3(g), polys))
            out["bt"][0].append(embed(to3(b), polys))
            n = len(polys); kk += [k] * n; ii += list(range(n)); img += [t] * n
            if t % 20 == 0:
                print(f"test {t}", flush=True)
        for name, (E, _) in out.items():
            np.savez(R / f"dgray_test_{name}.npz", E=np.concatenate(E), img=np.array(img), key=np.array(kk), idx=np.array(ii))
    elif cmd == "embed-train":
        from module_features import gray_of
        from pseudo_stress import load_data
        Q = np.load(R / "test_inv_lumq.npy")
        rng = np.random.default_rng(3)
        S, M = {"E": [], "y": [], "img": [], "fold": []}, {"E": [], "y": [], "img": [], "fold": []}
        for t, (fid, k, rgb, polys, yy) in enumerate(load_data()):
            g = gray_of(rgb).astype(np.float32); nb = rgb.max(axis=2) > 8
            S["E"].append(embed(to3(stretch(g, nb)), polys)); S["y"].append(yy); S["img"] += [t] * len(yy); S["fold"] += [int(k)] * len(yy)
            for v in range(2):
                M["E"].append(embed(to3(qmap(g, nb, Q[rng.integers(len(Q))])), polys)); M["y"].append(yy)
                M["img"] += [t * 2 + v] * len(yy); M["fold"] += [int(k)] * len(yy)
            if t % 50 == 0:
                print(f"train {t}", flush=True)
        for name, D in (("str", S), ("qm", M)):
            np.savez(R / f"dgray_train_{name}.npz", E=np.concatenate(D["E"]), y=np.concatenate(D["y"]), img=np.array(D["img"]), fold=np.array(D["fold"]))
    elif cmd == "fit":
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, roc_auc_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=4000, class_weight="balanced"))
        res = None
        for name, trn, ten in (("g0", "str", "bt"), ("g1", "str", "inv"), ("g2", "qm", "inv")):
            tr = np.load(R / f"dgray_train_{trn}.npz"); te = np.load(R / f"dgray_test_{ten}.npz")
            X, y, fold = rel(tr["E"], tr["img"]), tr["y"].astype(int), tr["fold"]
            oof = np.zeros(len(y))
            for f in np.unique(fold):
                m = fold == f
                oof[m] = mk().fit(X[~m], y[~m]).decision_function(X[m])
            print(f"{name}: 折外 AUROC {roc_auc_score(y, oof):.3f} AP {average_precision_score(y, oof):.3f}")
            s = pd.DataFrame({"key": te["key"], "idx": te["idx"], name: mk().fit(X, y).decision_function(rel(te["E"], te["img"]))})
            res = s if res is None else res.merge(s, on=["key", "idx"])
        res.to_csv(R / "dgray_test.csv", index=False)
        print("→ results/dgray_test.csv")


if __name__ == "__main__":
    main()
