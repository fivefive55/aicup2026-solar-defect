"""E18 溫度上限（天花板）版的考卷和分類器。

  python tools/ceiling_train.py      # → reports/exp_E18_ceiling.md、models/hotspot_ceil_*.pkl

依據（11/21 自動檢查）：測試偽彩色約 30% 的模組 p99 擠在整張最高值 3 階以內、最熱模組只比中位數高 8.5；
模擬「整張第 Q 百分位設成上限」時，Q=90 → 37.5%／34、Q=80 → 50%／3.5，測試落在中間 → 溫度上限約在第 80–95 百分位。

- 影像：灰階 →（上限 ceilQ：p2 → 0、pQ → 255，超過截斷）→ 上色 → BT.601 灰階。
- 訓練：原圖 ＋ 開發色表（inferno、plasma、magma）× 上限 Q ∈ {75, 85, 95}。
- 評分（留出）：hot、ironbow × Q ∈ {80, 85, 90}；另外看原始灰階不能退步。
- 比較：FEATS／ROBUST_FEATS × 只用原圖訓練／加上限增強（都拿掉 E8 可疑漏標、LR、整組留出、GT 框、門檻 0.5）。
"""
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from module_features import FEATS, ROBUST_FEATS, gray_of, module_feats  # noqa: E402
from pseudo_stress import load_data, lut_of  # noqa: E402

ALL = sorted(set(FEATS + ROBUST_FEATS))
DEV = ("inferno", "plasma", "magma")
TRAIN_Q = (75, 85, 95)
EVAL = [(cm, q) for cm in ("hot", "ironbow") for q in (80, 85, 90)]
_DATA = None


def render(rgb, cm, q):
    if cm is None:
        return rgb
    g = gray_of(rgb)
    nb = rgb.max(axis=2) > 8
    if q is not None and nb.sum() > 50:
        lo, hi = np.percentile(g[nb], [2, q])
        g = (g - lo) * 255.0 / max(hi - lo, 1.0)
    g8 = np.clip(np.round(g), 0, 255).astype(np.uint8)
    out = lut_of(cm)[g8]
    out[~nb] = 0
    return out


def _init():
    global _DATA
    _DATA = load_data()


def _feats(args):
    i, cm, q = args
    fid, k, rgb, polys, y = _DATA[i]
    f = module_feats(render(rgb, cm, q), polys)
    return [(fid, j, k, int(y[j]), *[f[j][c] for c in ALL]) for j in range(len(f))]


def table(pool, n, cm, q):
    rows = [r for part in pool.map(_feats, [(i, cm, q) for i in range(n)], chunksize=8) for r in part]
    return pd.DataFrame(rows, columns=["frame_id", "idx", "fold", "y", *ALL])


def main():
    import hotspot_classifier as H
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    key = set(zip(sus.frame_id, sus.idx))
    n = len(load_data())
    with Pool(6, initializer=_init) as pool:
        base = table(pool, n, None, None)
        aug = pd.concat([base] + [table(pool, n, cm, q) for cm in DEV for q in TRAIN_Q], ignore_index=True)
        print("訓練特徵完成", flush=True)
        evals = {f"{cm} ceil{q}": table(pool, n, cm, q) for cm, q in EVAL}
        print("評分特徵完成", flush=True)

    def clean(d):
        return d[[(f, i) not in key for f, i in zip(d.frame_id, d.idx)]]

    configs = {"FEATS／原圖": (FEATS, base), "ROBUST／原圖": (ROBUST_FEATS, base),
               "FEATS／上限增強": (FEATS, aug), "ROBUST／上限增強": (ROBUST_FEATS, aug)}
    models = {nm: {k: H.make("lr").fit(clean(d)[clean(d).fold != k][cols].values, clean(d)[clean(d).fold != k].y.values)
                   for k in "12345"} for nm, (cols, d) in configs.items()}

    def f1(d, nm):
        cols = configs[nm][0]
        p = np.zeros(len(d))
        for k in "12345":
            m = (d.fold == k).values
            if m.any():
                p[m] = models[nm][k].predict_proba(d.loc[m, cols].values)[:, 1]
        pred, y = p > 0.5, d.y.values == 1
        tp = (pred & y).sum()
        P, R = tp / max(pred.sum(), 1), tp / max(y.sum(), 1)
        return 2 * P * R / (P + R) if P + R else 0.0, P, R

    names = list(configs)
    L = ["# E18 溫度上限考卷（GT 框、整組留出、門檻 0.5；格子內是 F1（P／R））", "",
         "| 評分格 | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    L.append("| **原始灰階（不能退步）** | " + " | ".join("{:.3f}（{:.2f}／{:.2f}）".format(*f1(base, nm)) for nm in names) + " |")
    held = {nm: [] for nm in names}
    for cell, d in evals.items():
        s = [f1(d, nm) for nm in names]
        for nm, v in zip(names, s):
            held[nm].append(v[0])
        L.append(f"| {cell} | " + " | ".join("{:.3f}（{:.2f}／{:.2f}）".format(*v) for v in s) + " |")
    L.append("| **留出 6 格平均** | " + " | ".join(f"**{np.mean(held[nm]):.3f}**" for nm in names) + " |")
    (PROJ / "reports" / "exp_E18_ceiling.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    for nm, tag in (("ROBUST／上限增強", "robust_ceil"), ("FEATS／上限增強", "feats_ceil")):
        cols, d = configs[nm]
        d = clean(d)
        pickle.dump({"clf": H.make("lr").fit(d[cols].values, d.y.values), "feats": cols},
                    open(PROJ / "models" / f"hotspot_{tag}_all.pkl", "wb"))


if __name__ == "__main__":
    main()
