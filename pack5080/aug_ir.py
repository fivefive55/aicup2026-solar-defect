"""E27：做「像測試偽彩色」的 IR 訓練影像，給 YOLO 一起訓練。

  python aug_ir.py      # data/yolo_seg/images/IRaug/*.jpg、labels/IRaug/*.txt、all_aug.txt、all_aug.yaml

依據（11/23）：
- palette_check：測試偽彩色 169 張最像 ironbow、31 張最像 inferno；測試約 30% 模組頂到溫度上限。
- E26：模擬裡把對比拉大＋截斷（溫度上限）後，只看過原始灰階的分類器 AP 從 0.89 掉到 0.2–0.3 → 訓練要看過這種影像。
做法：每張訓練 IR（灰階）做一張變形版：
  1. 以 70% 機率拉對比：非黑像素 p2 → 0、pQ → 255，Q 在 85–99.5 之間隨機，超過的截斷（溫度上限）；30% 不拉。
  2. 上色：ironbow（85%）或 inferno（15%），框外的黑色維持黑。
  3. 照推論時的方式轉回灰階（BT.601，和 seg_utils.load_for_model 一樣）。
標籤直接複製。亂數固定（seed 0），重跑結果一樣；已存在的檔案跳過。
"""
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "yolo_seg"


def ironbow_lut():
    knots = [(0, (0, 0, 0)), (40, (40, 0, 90)), (90, (130, 0, 150)), (140, (210, 30, 70)),
             (185, (250, 110, 0)), (225, (255, 200, 30)), (255, (255, 255, 230))]
    lut = np.zeros((256, 3), np.float32)
    for (a, ca), (b, cb) in zip(knots, knots[1:]):
        for i in range(a, b + 1):
            t = (i - a) / (b - a)
            lut[i] = np.array(ca) * (1 - t) + np.array(cb) * t
    return lut.astype(np.uint8)


LUTS = {"ironbow": ironbow_lut(),
        "inferno": cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(1, -1), cv2.COLORMAP_INFERNO)[0][:, ::-1].copy()}


def render(rgb, rng):
    g = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    nb = rgb.max(axis=2) > 8
    if rng.random() < 0.7 and nb.sum() > 50:
        q = rng.uniform(85, 99.5)
        lo, hi = np.percentile(g[nb], [2, q])
        g = (g - lo) * 255.0 / max(hi - lo, 1.0)
    g8 = np.clip(np.round(g), 0, 255).astype(np.uint8)
    col = LUTS["ironbow" if rng.random() < 0.85 else "inferno"][g8]
    col[~nb] = 0
    y = (0.299 * col[..., 0] + 0.587 * col[..., 1] + 0.114 * col[..., 2]).round().clip(0, 255).astype(np.uint8)
    return np.stack([y, y, y], axis=2)


def main():
    rng = np.random.default_rng(0)
    (DATA / "images" / "IRaug").mkdir(parents=True, exist_ok=True)
    (DATA / "labels" / "IRaug").mkdir(parents=True, exist_ok=True)
    srcs = sorted((DATA / "images" / "IR").glob("*.jpg"))
    n = 0
    for p in srcs:
        dst = DATA / "images" / "IRaug" / p.name
        out = render(np.asarray(Image.open(p).convert("RGB")), rng)   # 亂數照順序抽，跳過時也要抽才會一樣
        if not dst.exists():
            tmp = dst.with_suffix(".tmp.jpg")
            Image.fromarray(out).save(tmp, quality=92)
            tmp.replace(dst)
            n += 1
        shutil.copy2(DATA / "labels" / "IR" / f"{p.stem}.txt", DATA / "labels" / "IRaug" / f"{p.stem}.txt")
    lines = (DATA / "all.txt").read_text(encoding="utf-8").split()
    lines += [f"./images/IRaug/{p.name}" for p in srcs]
    (DATA / "all_aug.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    y = (DATA / "all.yaml").read_text(encoding="utf-8").replace("train: all.txt", "train: all_aug.txt")
    (DATA / "all_aug.yaml").write_text(y, encoding="utf-8")
    print(f"IRaug：新做 {n} 張（共 {len(srcs)}）；all_aug.txt {len(lines)} 張", flush=True)


if __name__ == "__main__":
    main()
