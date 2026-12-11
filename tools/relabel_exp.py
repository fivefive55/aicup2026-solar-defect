"""E8 可疑漏標：訓練時照原標註／拿掉可疑模組／把可疑模組改成 hotspot，比較整組留出的結果。

  python tools/relabel_exp.py        # → reports/exp_E8_relabel.md

- 可疑模組：E6 的整組留出機率 p > SUS（用其他折訓練的模型算，沒偷看自己）而且標成正常。
- 每一折的訓練資料才做「拿掉／改標」；留出折不動，評分分兩種：
  原標註：全部模組照原標註算。
  不計可疑：可疑模組不算分（它們的真實答案不確定）。
- 指標：模組層級的 precision／recall／F1（位置用 GT 框時，TIoU_hotspot 幾乎等於這個 F1）。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
import hotspot_classifier as H  # noqa: E402
from module_features import FEATS  # noqa: E402

POS = ("G01", "G02", "G03", "G04")


def oof_variant(df, mode):
    p = np.zeros(len(df))
    for k in sorted(df.fold.unique()):
        tr = df[df.fold != k].copy()
        if mode == "drop":
            tr = tr[~tr.sus]
        elif mode == "flip":
            tr.loc[tr.sus, "y"] = 1
        clf = H.make("lr").fit(tr[FEATS].values, tr.y.values)
        te = (df.fold == k).values
        p[te] = clf.predict_proba(df.loc[te, FEATS].values)[:, 1]
    return p


def prf(y, pred):
    tp = int((pred & (y == 1)).sum())
    P = tp / max(pred.sum(), 1)
    R = tp / max((y == 1).sum(), 1)
    return P, R, (2 * P * R / (P + R) if P + R else 0.0), int(pred.sum())


def main():
    df = pd.read_csv(PROJ / "reports" / "ir_module_features.csv", dtype={"fold": str})
    base = H.oof(df, "lr")
    L = ["# E8 可疑漏標：拿掉或改標再訓練（IR hotspot，5 折整組留出，位置用 GT 框）", ""]
    for sus_thr in (0.9, 0.7):
        df["sus"] = (df.y == 0) & (base > sus_thr)
        L += [f"## 可疑門檻 p > {sus_thr}：{int(df.sus.sum())} 片（" +
              "、".join(f"{g} {n}" for g, n in df[df.sus].groupby("group").size().items()) + "）", "",
              "| 訓練方式 | 判斷門檻 | 評分 | 範圍 | precision | recall | F1 | 判成 hotspot 數 |", "|---|---|---|---|---|---|---|---|"]
        for mode, name in (("orig", "原標註"), ("drop", "拿掉可疑"), ("flip", "可疑改成 hotspot")):
            p = base if mode == "orig" else oof_variant(df, mode)
            for thr in (0.3, 0.5):
                for ev, mask in (("原標註", np.ones(len(df), bool)), ("不計可疑", ~df.sus.values)):
                    for scope, sm in (("全部", np.ones(len(df), bool)), ("G01–G04", df.group.isin(POS).values)):
                        m = mask & sm
                        P, R, F, n = prf(df.y.values[m], p[m] > thr)
                        L.append(f"| {name} | {thr} | {ev} | {scope} | {P:.3f} | {R:.3f} | **{F:.3f}** | {n} |")
        L.append("")
    (PROJ / "reports" / "exp_E8_relabel.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
