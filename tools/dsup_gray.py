"""11/26 晚：dsup（DINOv2 有監督熱點分類）套到「灰階 IR 測試影像」。
灰階測試＝訓練同領域：用和訓練完全相同的轉換（每張 p2–p98 拉滿 → ironbow 上色 → 模組裁切 → 減同張中位數 → LR）。
目的：①F1_TEXT 保險（灰階撐住的那個原因類別，Private 可能只有個位數配對）②灰階 hotspot 精度（目前 158 片估計只中約 7 片）。
框用 v53 的灰階 IR 框。
  python tools/dsup_gray.py embed   → results/dsup_gray_test.npz
  python tools/dsup_gray.py fit     → results/dsup_gray_test.csv（key, idx, p, in_v53, p_old）＋和舊分類器的比較
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from dino_sup import colorize_ironbow, embed, rel  # noqa: E402


def gray_keys(d):
    pc = set(pd.read_csv(PROJ / "results" / "v25_pc_rank.csv").key.unique())
    return [k for k in sorted(d) if "/IR/" in k and k not in pc and d[k]]


def main():
    cmd = sys.argv[1]
    d = json.loads((PROJ / "submissions" / "solar_v53_dsup.json").read_text(encoding="utf-8"))
    keys = gray_keys(d)
    if cmd == "embed":
        from pseudo_stress import lut_of
        lut = lut_of("ironbow").astype(np.uint8)
        E, img, kk, ii = [], [], [], []
        for t, k in enumerate(keys):
            rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
            e = embed(colorize_ironbow(rgb, lut), [o["points"] for o in d[k]])
            E.append(e); img += [t] * len(e); kk += [k] * len(e); ii += list(range(len(e)))
            if t % 25 == 0:
                print(f"{t}/{len(keys)}", flush=True)
        np.savez(PROJ / "results" / "dsup_gray_test.npz", E=np.concatenate(E), img=np.array(img), key=np.array(kk), idx=np.array(ii))
        print("→ results/dsup_gray_test.npz")
    elif cmd == "fit":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        tr = np.load(PROJ / "results" / "dsup_train.npz")
        X, y = rel(tr["E"], tr["img"]), tr["y"].astype(int)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=3000, class_weight="balanced")).fit(X, y)
        te = np.load(PROJ / "results" / "dsup_gray_test.npz")
        p = m.decision_function(rel(te["E"], te["img"]))
        S = pd.DataFrame({"key": te["key"], "idx": te["idx"], "p": p})
        S["in_v53"] = [d[k][i]["label"] == "hotspot" for k, i in zip(S.key, S.idx)]
        old = pd.read_csv(PROJ / "results" / "gray_rank.csv").rename(columns={"p": "p_old"})[["key", "idx", "p_old"]]
        S = S.merge(old, on=["key", "idx"], how="left").sort_values("p", ascending=False)
        S.to_csv(PROJ / "results" / "dsup_gray_test.csv", index=False)
        # 訓練 OOF 的分數尺度：正例中位、負例 p99（對照測試灰階的分數分布）
        oof = np.load(PROJ / "results" / "dsup_train.npz")
        print(f"灰階測試模組 {len(S)} 片、{S.key.nunique()} 張")
        for n in (50, 100, 158, 300):
            t = S.head(n)
            print(f"  dsup 前 {n}：和 v53 灰階 158 片重疊 {t.in_v53.sum()}、{t.key.nunique()} 張、分數 ≥ {t.p.min():.2f}")
        from scipy.stats import spearmanr
        print(f"  dsup 和舊分類器的 Spearman {spearmanr(S.p, S.p_old).correlation:.3f}")
        print(f"  v53 灰階 158 片在 dsup 的名次中位 {S.reset_index(drop=True).index[S.reset_index(drop=True).in_v53].to_series().median():.0f}")


if __name__ == "__main__":
    main()
