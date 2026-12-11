"""E12 場景版 hotspot 分類器：加上會認出場景的特徵（模組數、相對面積、影像亮度統計），用全部訓練資料訓練。

  python tools/train_scene.py    # → models/hotspot_scene_lr_all.pkl、hotspot_scene_hgb_all.pkl（存成 {"clf", "feats"}）

- 依據（E11）：測試影像在統計上很像訓練過的場景；訓練裡 G05–G12 的亮模組都沒標 hotspot，
  認得場景的模型能學到這個標註習慣，減少誤報。
- 驗證（E12，表格在 reports/實驗紀錄.md）：組內切塊 F1 LR 0.899／HGB 0.963（現在的相對特徵版 0.799）；
  整組留出 LR 0.758／HGB 0.077（現在 0.762）→ HGB 押「測試＝訓練過的場景」，LR 兩邊都不吃虧。
- 用原標註訓練（組內切塊時「拿掉可疑」沒有幫助）。
- 影像統計 ir_image_stats.csv 和 module_features.module_feats 的 img_* 是同一個算法。
"""
import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
import hotspot_classifier as H  # noqa: E402
from module_features import SCENE_FEATS  # noqa: E402


def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def main():
    df = pd.read_csv(PROJ / "reports" / "ir_module_features.csv", dtype={"fold": str})
    if "img_mean" not in df.columns:   # 舊版特徵表沒有 img_*；重新跑 module_features.py 後就直接有，不用 merge（避免 _x／_y 欄位）
        df = df.merge(pd.read_csv(PROJ / "reports" / "ir_image_stats.csv"), on="frame_id")
    for name, maker in (("lr", lambda: H.make("lr")), ("hgb", hgb)):
        clf = maker().fit(df[SCENE_FEATS].values, df.y.values)
        pickle.dump({"clf": clf, "feats": SCENE_FEATS}, open(PROJ / "models" / f"hotspot_scene_{name}_all.pkl", "wb"))
    # E12b（採用）：場景特徵 + 拿掉 E8 的可疑漏標（和 clean 版同一批訓練樣本，只差特徵）
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    key = set(zip(sus.frame_id, sus.idx))
    keep = df[[(f, i) not in key for f, i in zip(df.frame_id, df.idx)]]
    pickle.dump({"clf": H.make("lr").fit(keep[SCENE_FEATS].values, keep.y.values), "feats": SCENE_FEATS},
                open(PROJ / "models" / "hotspot_sceneclean_all.pkl", "wb"))
    for k in sorted(df.fold.unique()):
        tr = keep[keep.fold != k]
        pickle.dump({"clf": H.make("lr").fit(tr[SCENE_FEATS].values, tr.y.values), "feats": SCENE_FEATS},
                    open(PROJ / "models" / f"hotspot_sceneclean_not{k}.pkl", "wb"))
    print("存好 hotspot_scene_lr_all、hotspot_scene_hgb_all、hotspot_sceneclean_all／not{k}")


if __name__ == "__main__":
    main()
