"""E31：做「亮度分布和測試偽彩色一模一樣」的 IR 訓練影像（分位數對應），給 YOLO 微調用。

  python aug_qm.py      # data/yolo_seg/images/IRqm/*.jpg、labels/IRqm/、all_qm.txt／all_qm.yaml、fold4qm_train.txt／fold4qm_val.txt／fold4qm.yaml

依據（11/24，reports/熱點特徵分析_1124.md 和三家討論）：
- 測試偽彩色的 BT.601 亮度：最亮約 251 有明確上限，約 2% 像素平在最亮處、約 9% ≥ 240，整張偏亮。
- E27 用手寫色表、p2 → 0 的上色方式和測試不像 → YOLO 變差。這次不經過色表：
  每張訓練 IR（灰階）隨機挑一張測試偽彩色，把非黑像素的「名次」對應到那張測試影像同名次的亮度
  （單調，所以熱的還是熱；上限、壓縮、偏亮都和測試一樣）。黑色（框外）維持黑。
- 測試偽彩色的亮度分位數由程式從 data/test/IR/image 自動算（不看影像），只用像素統計、不用任何測試標註。
標籤直接複製（只做單調轉換，熱點仍在最熱處）。亂數固定（seed 0）；已存在的檔案跳過。
"""
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from seg_utils import is_pseudo_color  # noqa: E402

DATA = ROOT / "data" / "yolo_seg"
QS = np.linspace(0, 100, 1001)


def bt601(rgb):
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def test_quantiles():
    cache = DATA / "test_pseudo_lumq.npy"
    if cache.exists():
        return np.load(cache)
    Q = []
    for p in sorted((ROOT / "data" / "test" / "IR" / "image").glob("*.jpg")):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        if is_pseudo_color(rgb):
            Q.append(np.percentile(bt601(rgb.astype(np.float32))[rgb.max(axis=2) > 8], QS))
    Q = np.array(Q, np.float32)
    np.save(cache, Q)
    return Q


def qmap(rgb, q):
    g = bt601(rgb.astype(np.float32))
    nb = rgb.max(axis=2) > 8
    v = g[nb]
    order = np.argsort(v, kind="stable")
    r = np.empty(len(v), np.float32)
    r[order] = np.arange(len(v)) / max(len(v) - 1, 1) * 100.0      # 名次（0–100）
    out = np.zeros(g.shape, np.float32)
    out[nb] = np.interp(r, QS, q)
    y = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return np.stack([y, y, y], axis=2)


def write_list(name, lines):
    (DATA / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    Q = test_quantiles()
    rng = np.random.default_rng(0)
    for sub in ("images", "labels"):
        (DATA / sub / "IRqm").mkdir(parents=True, exist_ok=True)
    srcs = sorted((DATA / "images" / "IR").glob("*.jpg"))
    n = 0
    for p in srcs:
        q = Q[rng.integers(len(Q))]                     # 照順序抽，跳過時也抽，重跑一樣
        dst = DATA / "images" / "IRqm" / p.name
        if not dst.exists():
            tmp = dst.with_suffix(".tmp.jpg")
            Image.fromarray(qmap(np.asarray(Image.open(p).convert("RGB")), q)).save(tmp, quality=92)
            tmp.replace(dst)
            n += 1
        shutil.copy2(DATA / "labels" / "IR" / f"{p.stem}.txt", DATA / "labels" / "IRqm" / f"{p.stem}.txt")
    qm = lambda rel: rel.replace("/images/IR/", "/images/IRqm/")
    allv = (DATA / "all.txt").read_text(encoding="utf-8").split()
    write_list("all_qm.txt", allv + [f"./images/IRqm/{p.name}" for p in srcs])
    (DATA / "all_qm.yaml").write_text((DATA / "all.yaml").read_text(encoding="utf-8").replace("train: all.txt", "train: all_qm.txt"),
                                      encoding="utf-8")
    tr = (DATA / "fold4_train.txt").read_text(encoding="utf-8").split()
    va = (DATA / "fold4_val.txt").read_text(encoding="utf-8").split()
    write_list("fold4qm_train.txt", tr + [qm(x) for x in tr if "/images/IR/" in x])
    write_list("fold4qm_val.txt", [qm(x) for x in va if "/images/IR/" in x])          # 留出折 IR 的測試樣版本（只用來預測）
    y4 = (DATA / "fold4.yaml").read_text(encoding="utf-8").replace("fold4_train.txt", "fold4qm_train.txt")
    (DATA / "fold4qm.yaml").write_text(y4, encoding="utf-8")
    print(f"IRqm：新做 {n} 張（共 {len(srcs)}）；測試偽彩色分位數 {len(Q)} 張；all_qm {len(allv) + len(srcs)} 張", flush=True)


if __name__ == "__main__":
    main()
