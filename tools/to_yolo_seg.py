"""把 labelme 標註轉成 YOLO-seg 格式，並依 data/folds.csv 產生 5 折的清單和 data yaml。

輸出（預設 data/yolo_seg/）：
  images/{EO,IR}/train_xxxx.jpg   影像（複製；IR 的偽彩色處理之後在訓練增強裡做）
  labels/{EO,IR}/train_xxxx.txt   每行：class x1 y1 x2 y2 ...（0–1 正規化）
  fold{k}_train.txt / fold{k}_val.txt / all.txt   影像路徑清單（相對 yolo_seg 資料夾）
  fold{k}.yaml / all.yaml         Ultralytics 用的 data 設定
類別：0 solar_panel、1 hotspot、2 crack。EO、IR 放在同一個資料集（和官方 baseline 一樣共用一個模型）。

用法：python tools/to_yolo_seg.py [--out data/yolo_seg]
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
TRAIN = PROJ / "data" / "9_16_train_set" / "train"
CLASSES = ["solar_panel", "hotspot", "crack"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJ / "data" / "yolo_seg"))
    a = ap.parse_args()
    out = Path(a.out)

    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        fold_of = {r["frame_id"]: int(r["fold"]) for r in csv.DictReader(fh)}

    n_obj = 0
    for mod in ("EO", "IR"):
        (out / "images" / mod).mkdir(parents=True, exist_ok=True)
        (out / "labels" / mod).mkdir(parents=True, exist_ok=True)
        for fid in sorted(fold_of):
            d = json.loads((TRAIN / mod / "label" / f"{fid}.json").read_text(encoding="utf-8"))
            w, h = d["imageWidth"], d["imageHeight"]
            lines = []
            for s in d["shapes"]:
                pts = []
                for x, y in s["points"]:
                    pts += [min(max(x / w, 0.0), 1.0), min(max(y / h, 0.0), 1.0)]
                lines.append(f"{CLASSES.index(s['label'])} " + " ".join(f"{v:.6f}" for v in pts))
            n_obj += len(lines)
            (out / "labels" / mod / f"{fid}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            dst = out / "images" / mod / f"{fid}.jpg"
            if not dst.exists():
                shutil.copy2(TRAIN / mod / "image" / f"{fid}.jpg", dst)

    def paths(fids):
        # 開頭要有 "./"：Ultralytics 只把這種路徑當成相對清單檔所在的資料夾
        return [f"./images/{mod}/{f}.jpg" for f in fids for mod in ("EO", "IR")]

    allf = sorted(fold_of)
    (out / "all.txt").write_text("\n".join(paths(allf)) + "\n", encoding="utf-8")
    for k in range(1, 6):
        tr = [f for f in allf if fold_of[f] != k]
        va = [f for f in allf if fold_of[f] == k]
        (out / f"fold{k}_train.txt").write_text("\n".join(paths(tr)) + "\n", encoding="utf-8")
        (out / f"fold{k}_val.txt").write_text("\n".join(paths(va)) + "\n", encoding="utf-8")
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    # path 用 '.'：yaml 放在資料集資料夾裡，搬到 5080 或 Colab 時不必改路徑
    for k in range(1, 6):
        (out / f"fold{k}.yaml").write_text(
            f"path: .\ntrain: fold{k}_train.txt\nval: fold{k}_val.txt\nnames:\n{names}\n", encoding="utf-8")
    (out / "all.yaml").write_text(f"path: .\ntrain: all.txt\nval: fold1_val.txt\nnames:\n{names}\n", encoding="utf-8")
    print(f"完成：{len(allf) * 2} 張影像、{n_obj} 個物件 → {out}")


if __name__ == "__main__":
    main()
