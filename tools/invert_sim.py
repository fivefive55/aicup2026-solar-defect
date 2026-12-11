"""E26 偽彩色「照色表反推回灰階」vs 現在的 BT.601 亮度（本機模擬；GT 只用來評分）

  python tools/invert_sim.py   # → reports/exp_E26_invert.md

依據（11/23 palette_check）：測試偽彩色 169 張最像 ironbow、31 張最像 inferno → 可以照色表把顏色換回 0–255 的位置（溫度順序）。
- 模擬：訓練灰階 IR →（溫度上限 Q：p2→0、pQ→255）→ 上色（ironbow／inferno）。
  轉回來兩種：A＝BT.601 亮度（現況），B＝每個像素找最近的色表格，用格子位置當灰階。
- 分類器：clean（FEATS，整組留出，訓練只用原始灰階），看 AP 和 F1（>0）。熱點比例原樣（1.66%）和 7.5%。
- 另外報「原始灰階」當上限參考。
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from module_features import FEATS, gray_of, module_feats  # noqa: E402
from pseudo_stress import load_data, lut_of  # noqa: E402

CMS = ("ironbow", "inferno")
QS = (None, 85, 90)
_D = None
_LUT = {}


def _init():
    global _D
    _D = load_data()
    for cm in CMS:
        _LUT[cm] = lut_of(cm).astype(np.int32)


def colorize(rgb, cm, q):
    g = gray_of(rgb)
    nb = rgb.max(axis=2) > 8
    if q is not None and nb.sum() > 50:
        lo, hi = np.percentile(g[nb], [2, q])
        g = (g - lo) * 255.0 / max(hi - lo, 1.0)
    g8 = np.clip(np.round(g), 0, 255).astype(np.uint8)
    out = _LUT[cm][g8].astype(np.uint8)
    out[~nb] = 0
    return out


def invert(rgb, cm):
    """每個顏色找最近的色表格（先把影像裡出現的顏色去重，快很多）。"""
    lut = _LUT[cm]
    flat = rgb.reshape(-1, 3).astype(np.int32)
    code = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    uc, inv = np.unique(code, return_inverse=True)
    cols = np.stack([(uc >> 16) & 255, (uc >> 8) & 255, uc & 255], 1)
    d = ((cols[:, None, :] - lut[None]) ** 2).sum(-1)
    idx = d.argmin(1).astype(np.uint8)
    g = idx[inv].reshape(rgb.shape[:2])
    g[rgb.max(axis=2) <= 8] = 0
    return np.repeat(g[..., None], 3, axis=2)


def _feats(args):
    i, cm, q, mode = args
    fid, k, rgb, polys, y = _D[i]
    if cm is not None:
        c = colorize(rgb, cm, q)
        img = c if mode == "bt601" else invert(c, cm)
    else:
        img = rgb
    f = module_feats(img, polys)
    return [(fid, j, k, int(y[j]), *[f[j][c] for c in FEATS]) for j in range(len(f))]


def main():
    import hotspot_classifier as H
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    key = set(zip(sus.frame_id, sus.idx))
    n = len(load_data())
    jobs = [(None, None, "orig")] + [(cm, q, m) for cm in CMS for q in QS for m in ("bt601", "invert")]
    T = {}
    with Pool(6, initializer=_init) as pool:
        for cm, q, m in jobs:
            rows = [r for part in pool.map(_feats, [(i, cm, q, m) for i in range(n)], chunksize=8) for r in part]
            d = pd.DataFrame(rows, columns=["frame_id", "idx", "fold", "y", *FEATS])
            T[(cm, q, m)] = d[[(f, i) not in key for f, i in zip(d.frame_id, d.idx)]].reset_index(drop=True)
            print("完成", cm, q, m, flush=True)
    base = T[(None, None, "orig")]
    first = {k: H.make("lr").fit(base[base.fold != k][FEATS].values, base[base.fold != k].y.values) for k in "12345"}
    rng = np.random.default_rng(0)
    L = ["# E26 偽彩色轉回灰階：BT.601 亮度 vs 照色表反推（clean，整組留出，GT 框）", "",
         "| 模擬 | 轉回方式 | AP（1.66%） | F1（1.66%） | AP（7.5%） | F1（7.5%） |", "|---|---|---|---|---|---|"]
    for (cm, q, m), d in T.items():
        s = np.zeros(len(d))
        for k in "12345":
            mk = (d.fold == k).values
            s[mk] = first[k].decision_function(d.loc[mk, FEATS].values)
        y = d.y.values == 1
        pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
        sub = np.sort(np.r_[pos, rng.choice(neg, int(len(pos) * 0.925 / 0.075), replace=False)])

        def f1(yy, pp):
            tp = (yy & pp).sum()
            return 2 * tp / max(yy.sum() + pp.sum(), 1)
        L.append(f"| {cm or '原始灰階'} {'' if q is None else f'ceil{q}'} | {m} | {average_precision_score(y, s):.3f} | "
                 f"{f1(y, s > 0):.3f} | {average_precision_score(y[sub], s[sub]):.3f} | {f1(y[sub], s[sub] > 0):.3f} |")
        print(L[-1], flush=True)
    (PROJ / "reports" / "exp_E26_invert.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
