"""E15 偽彩色分支改進：在 E14 的壓力考卷（留出色表）上比較分類器。

  python tools/pseudo_train.py     # → reports/exp_E15_pseudo.md

比較（都用 LR、拿掉 E8 可疑漏標、5 折整組留出、門檻 0.5、GT 框）：
  A 現行：FEATS，只用原始灰階訓練（= hotspot_clean）
  B ROBUST_FEATS（排名、分位距正規化、飽和比例），只用原始灰階訓練
  C ROBUST_FEATS，原始灰階 + 開發色表（inferno、plasma、magma）× 4 種亮度範圍（含飽和）一起訓練
  D FEATS，和 C 一樣的增強訓練（分開看「換特徵」和「加模擬資料」）
評分：留出色表（hot、ironbow、jet）× 4 種亮度範圍 × JPEG 有無，共 24 格；另外看原始灰階（不能退步）。
開發色表從不出現在評分裡；留出色表從不出現在訓練裡。
"""
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from module_features import FEATS, ROBUST_FEATS, module_feats  # noqa: E402
from pseudo_stress import DEV, HELD, RANGES, load_data, lut_of, transform  # noqa: E402

ALL = sorted(set(FEATS + ROBUST_FEATS))
_DATA = None


def _init():
    global _DATA
    _DATA = load_data()


def _feats(args):
    i, cm, rn, jp = args
    fid, k, rgb, polys, y = _DATA[i]
    img = transform(rgb, lut_of(cm) if cm else None, RANGES[rn], jp)
    f = module_feats(img, polys)
    return [(fid, j, k, int(y[j]), *[f[j][c] for c in ALL]) for j in range(len(f))]


def table(pool, n, cm, rn, jp):
    rows = [r for part in pool.map(_feats, [(i, cm, rn, jp) for i in range(n)], chunksize=8) for r in part]
    return pd.DataFrame(rows, columns=["frame_id", "idx", "fold", "y", *ALL])


def main():
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    key = set(zip(sus.frame_id, sus.idx))
    n = len(load_data())
    with Pool(6, initializer=_init) as pool:
        base = table(pool, n, None, "full", False)
        print("原始灰階特徵完成", flush=True)
        aug = [base] + [table(pool, n, cm, rn, False) for cm in DEV for rn in RANGES]
        print("增強訓練特徵完成", flush=True)
        evals = {(cm, rn, jp): table(pool, n, cm, rn, jp) for cm in HELD for rn in RANGES for jp in (False, True)}
        print("評分特徵完成", flush=True)
    aug_df = pd.concat(aug, ignore_index=True)

    def clean(d):
        return d[[(f, i) not in key for f, i in zip(d.frame_id, d.idx)]]

    import hotspot_classifier as H
    configs = {"A 現行 FEATS／灰階": (FEATS, base), "B ROBUST／灰階": (ROBUST_FEATS, base),
               "C ROBUST／灰階＋增強": (ROBUST_FEATS, aug_df), "D FEATS／灰階＋增強": (FEATS, aug_df)}
    models = {}
    for name, (cols, tr_df) in configs.items():
        tr_df = clean(tr_df)
        models[name] = {k: H.make("lr").fit(tr_df[tr_df.fold != k][cols].values, tr_df[tr_df.fold != k].y.values)
                        for k in "12345"}

    def f1(d, name, thr=0.5):
        cols = configs[name][0]
        p = np.zeros(len(d))
        for k in "12345":
            m = (d.fold == k).values
            if m.any():
                p[m] = models[name][k].predict_proba(d.loc[m, cols].values)[:, 1]
        pred, y = p > thr, d.y.values == 1
        tp = int((pred & y).sum())
        P, R = tp / max(pred.sum(), 1), tp / max(y.sum(), 1)
        return 2 * P * R / (P + R) if P + R else 0.0

    names = list(configs)
    L = ["# E15 偽彩色分支：留出色表上的 hotspot F1（GT 框、整組留出、門檻 0.5）", "",
         "| 評分格 | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    L.append("| **原始灰階（不能退步）** | " + " | ".join(f"{f1(base, nm):.3f}" for nm in names) + " |")
    held_scores = {nm: [] for nm in names}
    for (cm, rn, jp), d in evals.items():
        s = [f1(d, nm) for nm in names]
        for nm, v in zip(names, s):
            held_scores[nm].append(v)
        L.append(f"| {cm} {rn}{' jpeg' if jp else ''} | " + " | ".join(f"{v:.3f}" for v in s) + " |")
    L.append("| **留出 24 格平均** | " + " | ".join(f"**{np.mean(held_scores[nm]):.3f}**" for nm in names) + " |")
    L.append("| 留出 24 格最差 | " + " | ".join(f"{np.min(held_scores[nm]):.3f}" for nm in names) + " |")
    (PROJ / "reports" / "exp_E15_pseudo.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    # 存 C 版（全資料）給之後組上傳檔
    cols, tr_df = configs["C ROBUST／灰階＋增強"]
    tr_df = clean(tr_df)
    pickle.dump({"clf": H.make("lr").fit(tr_df[cols].values, tr_df.y.values), "feats": cols},
                open(PROJ / "models" / "hotspot_pseudo_all.pkl", "wb"))


if __name__ == "__main__":
    main()
