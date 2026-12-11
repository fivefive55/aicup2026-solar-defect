"""IR 每片模組判斷是不是 hotspot：5 折整組留出、門檻掃描、用 GT 框算 hotspot 的 F1_TIoU。

  python tools/module_features.py && python tools/hotspot_classifier.py   # → reports/exp_E6_hotspot.md

- 模型：class-balanced LR、HistGradientBoosting（class_weight balanced）、單一特徵規則（z_p99）。
- 每折只用其他折訓練（整組留出），所以每個 group 的分數都是「沒看過這個場景」的情況。
- F1_TIoU：位置用 GT 框（定位完美），類別換成預測的 → 只看分類對 hotspot、solar_panel 分數的影響。
- 每組的 hotspot 召回率：F1_TEXT 要求每個成因類別至少配對到一個，所以每組都要抓得到。
"""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from evaluate import evaluate, load_gt  # noqa: E402
from module_features import FEATS  # noqa: E402


def make(name):
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          class_weight="balanced", random_state=0)


def oof(df, name):
    p = np.zeros(len(df))
    for k in sorted(df.fold.unique()):
        tr, te = df.fold != k, df.fold == k
        clf = make(name).fit(df.loc[tr, FEATS].values, df.loc[tr, "y"].values)
        p[te.values] = clf.predict_proba(df.loc[te, FEATS].values)[:, 1]
    return p


def tiou(df, prob, thr, gt, gtpoly):
    pred = {}
    for (fid, i), pr in zip(zip(df.frame_id, df.idx), prob):
        key = f"train/IR/image/{fid}.jpg"
        pred.setdefault(key, []).append({"label": "hotspot" if pr > thr else "solar_panel",
                                         "points": gtpoly[key][i]})
    return evaluate(pred, gt)


def main():
    df = pd.read_csv(PROJ / "reports" / "ir_module_features.csv", dtype={"fold": str})
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        groups = {r["frame_id"]: r["group"] for r in csv.DictReader(fh)}
    frames = sorted(df.frame_id.unique())
    gt = {k: v for k, v in load_gt(PROJ / "data" / "9_16_train_set", frames, groups).items() if "/IR/" in k}
    import json
    gtpoly = {}
    for fid in frames:
        d = json.loads((PROJ / "data" / "9_16_train_set" / "train" / "IR" / "label" / f"{fid}.json").read_text(encoding="utf-8"))
        gtpoly[f"train/IR/image/{fid}.jpg"] = [s["points"] for s in d["shapes"] if len(s["points"]) >= 3]

    probs = {"rule z_p99": 1 / (1 + np.exp(-(df.z_p99.values - 3.0))),
             "lr": oof(df, "lr"), "hgb": oof(df, "hgb")}
    pos_groups = sorted(df[df.y == 1].group.unique())
    L = ["# E6 IR hotspot 分類器（每片模組；5 折整組留出；位置用 GT 框）", "",
         f"模組 {len(df)} 片，hotspot {int(df.y.sum())} 片。特徵見 `tools/module_features.py`（都是和同影像其他模組比的相對值）。", "",
         "## 每折的 AP（hotspot 對 solar_panel）", "", "| 方法 | " + " | ".join(f"折{k}" for k in sorted(df.fold.unique())) + " | 合併 |",
         "|---" * 7 + "|"]
    for name, p in probs.items():
        aps = []
        for k in sorted(df.fold.unique()):
            m = (df.fold == k).values
            aps.append(f"{average_precision_score(df.y[m], p[m]):.3f}" if df.y[m].sum() else "—")
        L.append(f"| {name} | " + " | ".join(aps) + f" | {average_precision_score(df.y, p):.3f} |")
    L += ["", "## 門檻掃描（合併 5 折；F1_TIoU 只算 IR；每組召回率 = 該組 hotspot 被判成 hotspot 的比例）", "",
          "| 方法 | 門檻 | TIoU_hotspot | TIoU_solar_panel | 預測 hotspot 數 | " + " | ".join(f"{g} 召回" for g in pos_groups) + " |",
          "|---" * (5 + len(pos_groups)) + "|"]
    best = {}
    for name, p in probs.items():
        for thr in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
            r = tiou(df, p, thr, gt, gtpoly)
            rec = [f"{(p[(df.group == g).values & (df.y == 1).values] > thr).mean():.2f}" for g in pos_groups]
            L.append(f"| {name} | {thr} | {r['TIoU_hotspot']:.4f} | {r['TIoU_solar_panel']:.4f} | {(p > thr).sum()} | " + " | ".join(rec) + " |")
            if r["TIoU_hotspot"] > best.get(name, (0,))[0]:
                best[name] = (r["TIoU_hotspot"], thr)
    L += ["", "各方法最好的門檻：" + "、".join(f"{n} {t}（{v:.4f}）" for n, (v, t) in best.items()), ""]
    # 全資料模型存起來，給測試集和第 1 折預測框用
    for name in ("lr", "hgb"):
        clf = make(name).fit(df[FEATS].values, df.y.values)
        (PROJ / "models").mkdir(exist_ok=True)
        pickle.dump(clf, open(PROJ / "models" / f"hotspot_{name}_all.pkl", "wb"))
        for k in sorted(df.fold.unique()):
            c = make(name).fit(df.loc[df.fold != k, FEATS].values, df.loc[df.fold != k, "y"].values)
            pickle.dump(c, open(PROJ / "models" / f"hotspot_{name}_not{k}.pkl", "wb"))
    (PROJ / "reports" / "exp_E6_hotspot.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
