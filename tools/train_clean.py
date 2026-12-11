"""E8 採用版：訓練時拿掉「可疑漏標」再訓練 hotspot LR，存成 models/hotspot_clean_*.pkl。

  python tools/train_clean.py

- 可疑漏標：標成正常，但 E6 的整組留出機率 > 0.9（114 片，大多在沒標 hotspot 的 G07–G12）。
  做法類似 confident learning（Northcutt 等 2021）：用沒看過該樣本的模型找出標註可疑的樣本，從訓練中移除。
- 判斷門檻 0.5（E8：5 折都不比原版差，合併 F1 0.711 → 0.762）。
- 小提醒：可疑名單是用全部 5 折的整組留出機率算的，not{k} 模型拿掉的名單間接用到第 k 折，有一點點樂觀偏差。
"""
import pickle
import sys
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
import hotspot_classifier as H  # noqa: E402
from module_features import FEATS  # noqa: E402

SUS = 0.9


def main():
    df = pd.read_csv(PROJ / "reports" / "ir_module_features.csv", dtype={"fold": str})
    df["sus"] = (df.y == 0) & (H.oof(df, "lr") > SUS)
    df[df.sus][["frame_id", "idx", "group"]].to_csv(PROJ / "reports" / "e8_suspects.csv", index=False)
    keep = df[~df.sus]
    (PROJ / "models").mkdir(exist_ok=True)
    pickle.dump(H.make("lr").fit(keep[FEATS].values, keep.y.values), open(PROJ / "models" / "hotspot_clean_all.pkl", "wb"))
    for k in sorted(df.fold.unique()):
        tr = keep[keep.fold != k]
        pickle.dump(H.make("lr").fit(tr[FEATS].values, tr.y.values), open(PROJ / "models" / f"hotspot_clean_not{k}.pkl", "wb"))
    print(f"拿掉 {int(df.sus.sum())} 片可疑模組，模型存到 models/hotspot_clean_*.pkl；名單 reports/e8_suspects.csv")


if __name__ == "__main__":
    main()
