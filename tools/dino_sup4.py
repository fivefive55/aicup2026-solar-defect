"""11/26 Fable：以 dsup2-wide 的做法（經驗色表、分位數色調、縮到測試模組大小）為底，加翻轉增強與測試時翻轉平均。
- 訓練：每張訓練影像 NV=2 個上色版本（新的亂數種子），每片模組嵌入原圖、水平翻轉、垂直翻轉三份（都當訓練樣本，同一張影像同一組 img id）。
- 測試：每片模組 4 種翻轉（原、水平、垂直、兩者）的嵌入平均。
- LR 只用廣角（每張模組數 ≥40）訓練影像，同 p_wide；另外也輸出全部訓練影像版。
  python tools/dino_sup4.py embed-test    → results/dsup4_test.npz
  python tools/dino_sup4.py embed-train   → results/dsup4_train.npz
  python tools/dino_sup4.py fit           → results/dsup4_test.csv（key, idx, p4_wide, p4_all）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from dino_sup import MEAN, STD, crops, model, rel  # noqa: E402
from dino_sup2 import WIDE, colorize, test_module_area  # noqa: E402

R = PROJ / "results"
NV = 2


@torch.no_grad()
def emb_crops(cs):
    res = []
    for b in range(0, len(cs), 64):
        x = torch.from_numpy((cs[b:b + 64].astype(np.float32) / 255 - MEAN) / STD).permute(0, 3, 1, 2)
        hs = model()(pixel_values=x).last_hidden_state
        res.append(torch.cat([hs[:, 0], hs[:, 1:].mean(1)], 1).numpy())
    return np.concatenate(res)


def main():
    cmd = sys.argv[1]
    if cmd == "embed-test":
        v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
        keys = sorted(pd.read_csv(R / "v25_pc_rank.csv").key.unique())
        E, img, kk, ii = [], [], [], []
        for t, k in enumerate(keys):
            rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
            cs = crops(rgb, [o["points"] for o in v25[k]])
            e = np.mean([emb_crops(np.ascontiguousarray(c)) for c in (cs, cs[:, :, ::-1], cs[:, ::-1], cs[:, ::-1, ::-1])], 0)
            E.append(e); img += [t] * len(e); kk += [k] * len(e); ii += list(range(len(e)))
            if t % 20 == 0:
                print(f"test {t}/{len(keys)}", flush=True)
        np.savez(R / "dsup4_test.npz", E=np.concatenate(E), img=np.array(img), key=np.array(kk), idx=np.array(ii))
    elif cmd == "embed-train":
        from pseudo_stress import load_data
        lut = np.load(R / "test_empirical_lut.npy"); Q = np.load(R / "test_pseudo_lumq.npy"); tarea = test_module_area()
        rng = np.random.default_rng(7)
        E, y, img, fold, nmod, flip = [], [], [], [], [], []
        data = load_data()
        for t, (fid, k, rgb, polys, yy) in enumerate(data):
            for v in range(NV):
                cs = crops(colorize(rgb, polys, lut, Q[rng.integers(len(Q))], tarea), polys)
                for fi, c in enumerate((cs, cs[:, :, ::-1], cs[:, ::-1])):
                    E.append(emb_crops(np.ascontiguousarray(c)))
                    y.append(yy); img += [t * NV + v] * len(yy); fold += [int(k)] * len(yy); nmod += [len(yy)] * len(yy); flip += [fi] * len(yy)
            if t % 50 == 0:
                print(f"train {t}/{len(data)}", flush=True)
        np.savez(R / "dsup4_train.npz", E=np.concatenate(E), y=np.concatenate(y), img=np.array(img), fold=np.array(fold),
                 nmod=np.array(nmod), flip=np.array(flip))
    elif cmd == "fit":
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import average_precision_score, roc_auc_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        tr = np.load(R / "dsup4_train.npz")
        # 同一 img id 內含 3 種翻轉：rel 要分開減（img×flip）
        gid = tr["img"] * 3 + tr["flip"]
        X, y, fold, nmod, flip = rel(tr["E"], gid), tr["y"].astype(int), tr["fold"], tr["nmod"], tr["flip"]
        te = np.load(R / "dsup4_test.npz"); Xt = rel(te["E"], te["img"])
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=4000, class_weight="balanced"))
        out = pd.DataFrame({"key": te["key"], "idx": te["idx"]})
        ev0 = flip == 0
        for name, sub in [("wide", nmod >= WIDE), ("all", np.ones(len(y), bool))]:
            oof = np.full(len(y), np.nan)
            for f in np.unique(fold):
                m = fold == f
                if y[sub & ~m].sum() >= 5:
                    oof[m & ev0] = mk().fit(X[sub & ~m], y[sub & ~m]).decision_function(X[m & ev0])
            ev = ev0 & ~np.isnan(oof)
            print(f"{name}: 折外（原向）AUROC {roc_auc_score(y[ev], oof[ev]):.3f} AP {average_precision_score(y[ev], oof[ev]):.3f}")
            out[f"p4_{name}"] = mk().fit(X[sub], y[sub]).decision_function(Xt)
        out.to_csv(R / "dsup4_test.csv", index=False)
        print("→ results/dsup4_test.csv")


if __name__ == "__main__":
    main()
