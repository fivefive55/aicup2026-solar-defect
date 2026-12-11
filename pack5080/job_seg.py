"""5080 工作：3 類 YOLO-seg（solar_panel／hotspot／crack）訓練與預測。

  python job_seg.py train   --fold 1 [--model yolo11m-seg.pt --imgsz 1280 --epochs 100 --batch 4]
  python job_seg.py predict --fold 1      # 留出折 → out/val_pred_f1.json；測試集 → out/test_pred_f1.json

- 資料：data/yolo_seg（本機 tools/to_yolo_seg.py 產生）、data/test/{EO,IR}/image。
- 訓練中斷後再點一次 START.bat：同一步會重跑，這支程式看到 last.pt 就續跑。
- 預測檔：每個框存成 4 點四邊形 + 類別 + 分數（conf 0.05 全存，門檻在本機選）。
- 依據：Copy-Paste 增強（Ghiasi 等 2021）；四邊形輸出見本機 reports/實驗紀錄.md 的 E1。
"""
import argparse
import json
import time
from pathlib import Path

import kit
import numpy as np
from seg_utils import load_for_model, quad

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "yolo_seg"
RUNS = ROOT / "runs"
OUT = ROOT / "out"


# Ultralytics 的進度條用 \r 而且不換行；先補一個換行，run.ps1 才認得行首的 @@P／@@M
def progress(done, total, msg=""):
    print(flush=True)
    kit.progress(done, total, msg)


def say(msg):
    print(flush=True)
    kit.say(msg)


def write_yaml(fold):
    """yaml 的 path 寫成絕對路徑（Ultralytics 會把相對路徑接到它自己的預設資料夾）。"""
    src = DATA / ("all.yaml" if fold == "all" else f"{fold}.yaml" if (DATA / f"{fold}.yaml").exists() else f"fold{fold}.yaml")
    dst = DATA / f"_run_{fold}.yaml"
    dst.write_text(src.read_text(encoding="utf-8").replace("path: .", f"path: {DATA.as_posix()}"), encoding="utf-8")
    return dst


def add_progress(model, epochs):
    st = {"i": 0, "t0": time.time()}

    def on_epoch_start(tr):
        st["i"] = 0

    def on_batch_end(tr):
        st["i"] += 1
        nb = len(tr.train_loader)
        progress(tr.epoch * nb + st["i"], epochs * nb, f"epoch {tr.epoch + 1}/{epochs}")

    def on_fit_epoch_end(tr):
        if tr.epoch + 1 > epochs:                # 訓練結束後的最終驗證也會觸發，不重複報
            return
        m = tr.metrics or {}
        say(f"epoch {tr.epoch + 1}/{epochs}  mask mAP50={m.get('metrics/mAP50(M)', 0):.3f}  "
                f"mAP50-95={m.get('metrics/mAP50-95(M)', 0):.3f}")

    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_batch_end", on_batch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)


def train(a):
    from ultralytics import YOLO
    kit.setup_gpu()
    name = a.name or f"seg_fold{a.fold}"
    last = RUNS / name / "weights" / "last.pt"
    resume = last.exists()
    model = YOLO(str(last) if resume else a.model)
    add_progress(model, a.epochs)
    say(("續跑 " if resume else "開始 ") + f"{name}：{a.model} imgsz={a.imgsz} batch={a.batch} epochs={a.epochs}")
    model.train(
        data=str(write_yaml(a.fold)), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch,
        workers=kit.loader_workers(), project=str(RUNS), name=name, exist_ok=True, resume=resume,
        lr0=a.lr0, seed=a.seed, deterministic=False, cos_lr=True, patience=a.patience,   # 0 = 不提早停止（全資料訓練用，驗證集在訓練資料裡）
        copy_paste=0.3, copy_paste_mode="flip", mosaic=0.5, close_mosaic=10,
        degrees=5.0, perspective=0.0005, fliplr=0.5, flipud=0.0,
        hsv_h=0.0, hsv_s=0.3, hsv_v=0.3,        # 不改色相：IR 是灰階，EO 的顏色和裂紋有關
        overlap_mask=False,                      # 模組彼此緊貼，各自獨立的遮罩比較準
        plots=False,
    )
    say(f"{name} 訓練完成")


CONF, MAXDET = 0.05, 400   # --conf 調低（例如 0.001）時，讓每片模組都有 hotspot 分數可排序（Fable 11/24）


def predict_list(model, items, imgsz, out_json, label, flip=False):
    """items: [(影像路徑, 模態, 提交用 key)]。flip：左右翻轉後推論，座標翻回原圖（11/29 框形集成的 TTA）。"""
    names = model.names
    pred, n_conv = {}, 0
    t0 = time.time()
    for i, (path, mod, key) in enumerate(items, 1):
        img, conv = load_for_model(path, mod)
        n_conv += conv
        W = img.shape[1]
        if flip:
            img = np.ascontiguousarray(img[:, ::-1])
        r = model.predict(img, imgsz=imgsz, conf=CONF, max_det=MAXDET, retina_masks=True, verbose=False)[0]
        objs = []
        if r.masks is not None:
            for poly, c, s in zip(r.masks.xy, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                if len(poly) >= 3:
                    q = quad(poly)
                    if flip:
                        q = [(W - x, y) for x, y in q][::-1]
                    objs.append({"label": names[int(c)], "score": round(float(s), 4),
                                 "points": [[round(float(x), 1), round(float(y), 1)] for x, y in q]})
        pred[key] = objs
        progress(i, len(items), label)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(pred, allow_nan=False), encoding="utf-8")
    say(f"{label}：{len(items)} 張，偽彩色轉灰階 {n_conv} 張，{time.time() - t0:.0f} 秒 → {out_json.name}")


def predict(a):
    from ultralytics import YOLO
    kit.setup_gpu()
    name = a.name or f"seg_fold{a.fold}"
    w = RUNS / name / "weights" / "last.pt"
    model = YOLO(str(w))
    tag = a.fold if not a.name else (a.name[4:] if a.name.startswith("seg_") else a.name)
    out = OUT / a.out_sub if a.out_sub else OUT
    if a.fold != "all":
        val = []
        for rel in (DATA / f"fold{a.fold}_val.txt").read_text(encoding="utf-8").split():
            rel = rel.lstrip("﻿")   # ./images/EO/train_0001.jpg
            rel = rel[2:] if rel.startswith("./") else rel
            mod, fname = rel.split("/")[-2:]
            val.append((DATA / rel, mod, f"train/{mod}/image/{fname}"))
        predict_list(model, val, a.imgsz, out / f"val_pred_f{a.fold}.json", f"預測留出折 {a.fold}")
        if a.out_sub and a.out_sub.startswith("geo_"):
            predict_list(model, val, a.imgsz, out / f"val_pred_f{a.fold}_flip.json", f"翻轉預測留出折 {a.fold}", flip=True)
    test = []
    for mod in ("EO", "IR"):
        for p in sorted((ROOT / "data" / "test" / mod / "image").glob("*.jpg")):
            test.append((p, mod, f"test/{mod}/image/{p.name}"))
    predict_list(model, test, a.imgsz, out / f"test_pred_f{tag}.json", "預測測試集")
    if a.out_sub and a.out_sub.startswith("geo_"):   # 11/29 框形集成：只有 run_geo.sh 的工作多跑翻轉版
        predict_list(model, test, a.imgsz, out / f"test_pred_f{tag}_flip.json", "翻轉預測測試集", flip=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "predict"])
    ap.add_argument("--fold", default="1")
    ap.add_argument("--model", default="yolo11m-seg.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0, help="換種子做第二個模型（集成用）")
    ap.add_argument("--conf", type=float, default=None, help="預測信心下限（預設 0.05）")
    ap.add_argument("--keep-color", action="store_true", help="E36：偽彩色測試影像不轉灰階，直接彩色推論")
    ap.add_argument("--lr0", type=float, default=0.01, help="起始學習率（從已訓練的權重微調時調低）")
    ap.add_argument("--name", help="runs 底下的資料夾名稱（預設 seg_fold<fold>）")
    ap.add_argument("--out-sub", help="預測檔存到 out/<這個>/，例如換模型時不蓋掉舊結果")
    a = ap.parse_args()
    if a.conf is not None:
        CONF, MAXDET = a.conf, (1000 if a.conf < 0.05 else 400)
    if a.keep_color:
        import seg_utils
        seg_utils.KEEP_COLOR = True
    train(a) if a.mode == "train" else predict(a)
