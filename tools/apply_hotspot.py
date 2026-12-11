"""把 IR 的模組重新分類：YOLO-seg 給模組框（solar_panel 或 hotspot 都當模組），hotspot 分類器決定類別。

  # 第 1 折驗證（分類器用沒看過第 1 折的 hotspot_lr_not1.pkl）
  python tools/apply_hotspot.py --pred results/5080_f1/out/val_pred_f1.json --fold 1
  # 測試集 → 提交檔
  python tools/apply_hotspot.py --pred results/5080_f1/out/test_pred_f1.json --model models/hotspot_lr_all.pkl \
      --out submissions/xxx.json

- EO 照原本的後處理（postprocess.py）；IR 的所有框先合成 solar_panel 再做 NMS，再逐片分類。
- 測試 IR 偽彩色：特徵用 BT.601 灰階（module_features.gray_of），和 5080 預測時的轉換一樣，全自動。
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from evaluate import evaluate, load_gt  # noqa: E402
from module_features import FEATS, module_feats  # noqa: E402
from postprocess import process  # noqa: E402

sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import is_pseudo_color  # noqa: E402


def image_path(key):
    split, mod, _, name = key.split("/")
    if split == "train":
        return PROJ / "data" / "9_16_train_set" / "train" / mod / "image" / name
    return PROJ / "data" / "9_30_test_set" / "test" / mod / "image" / name


def unpack(clf):
    """場景版模型存成 {"clf", "feats"}；舊模型只有分類器、用 FEATS。"""
    return (clf["clf"], clf["feats"]) if isinstance(clf, dict) else (clf, FEATS)


def relabel(raw, clf, thr, panel_thr, reasons, clf_pseudo=None):
    """raw：5080 的原始預測。回傳提交格式（EO 照舊，IR 重新分類）。
    clf_pseudo：偽彩色 IR 改用這個分類器（場景版的影像統計在偽彩色上不可靠，E12）。"""
    ir_raw = {k: [{**o, "label": "solar_panel"} for o in v if o["label"] in ("solar_panel", "hotspot")]
              for k, v in raw.items() if "/IR/" in k}
    eo_raw = {k: v for k, v in raw.items() if "/EO/" in k}
    th = {"solar_panel": panel_thr, "hotspot": 0.2, "crack": 0.2}
    out = process(eo_raw, th, reasons)
    ir = process(ir_raw, th, reasons)
    main_m = unpack(clf)
    pseudo_m = unpack(clf_pseudo) if clf_pseudo is not None else main_m
    n_hot = 0
    for key, objs in ir.items():
        if objs:
            rgb = np.asarray(Image.open(image_path(key)).convert("RGB"))
            m, feats = pseudo_m if is_pseudo_color(rgb) else main_m
            f = module_feats(rgb, [o["points"] for o in objs])
            p = m.predict_proba(np.array([[d[c] for c in feats] for d in f]))[:, 1]
            for o, pr in zip(objs, p):
                if pr > thr:
                    o["label"] = "hotspot"
                    o["reason"] = reasons.get("hotspot", "")
                    n_hot += 1
        out[key] = objs
    return out, n_hot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--fold", help="給的話就在這一折上評分")
    ap.add_argument("--model", help="預設：--fold 時用 hotspot_lr_not{fold}.pkl")
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--panel-thr", type=float, default=0.3)
    ap.add_argument("--pseudo-model", help="偽彩色 IR 改用這個模型（例如場景版主模型 + clean 版偽彩色）")
    ap.add_argument("--out")
    a = ap.parse_args()
    model = a.model or PROJ / "models" / f"hotspot_lr_not{a.fold}.pkl"
    clf = pickle.load(open(model, "rb"))
    clf_p = pickle.load(open(a.pseudo_model, "rb")) if a.pseudo_model else None
    reasons = json.loads((PROJ / "reports" / "reasons_hedge.json").read_text(encoding="utf-8"))
    raw = json.loads(Path(a.pred).read_text(encoding="utf-8"))
    out, n_hot = relabel(raw, clf, a.thr, a.panel_thr, reasons, clf_p)
    print(f"IR 判成 hotspot：{n_hot} 片（門檻 {a.thr}，模型 {Path(model).name}）")
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print("寫出", a.out)
    if a.fold:
        with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        groups = {r["frame_id"]: r["group"] for r in rows}
        frames = [r["frame_id"] for r in rows if r["fold"] == a.fold]
        gt = load_gt(PROJ / "data" / "9_16_train_set", frames, groups)
        for name, sub in (("IR", {k: v for k, v in gt.items() if "/IR/" in k}), ("全部", gt)):
            r = evaluate(out, sub)
            print(f"{name}：F1_TIoU {r['F1_TIoU']:.4f}  panel {r['TIoU_solar_panel']}  hotspot {r['TIoU_hotspot']}  "
                  f"crack {r['TIoU_crack']}  配對到的異常 {r['n_matched_anomaly']}/{r['n_gt_anomaly']}")


if __name__ == "__main__":
    main()
