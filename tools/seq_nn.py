"""偽彩色測試影像之間有沒有近重複（同一段連拍）：每張找縮圖最像的前 3 張，再用 ORB＋單應矩陣確認。
對照：訓練 IR 同一組（group）裡的影像，用同樣方法。只輸出統計，不看影像。
  python tools/seq_nn.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import is_pseudo_color  # noqa: E402
from seq_check import gray, inl, thumb  # noqa: E402


def nn_stats(name, paths):
    G = {p: gray(p) for p in paths}
    T = np.stack([thumb(G[p]) for p in paths]) / 64.0
    S = T @ T.T
    np.fill_diagonal(S, -1)
    best = []
    for i, p in enumerate(paths):
        cand = np.argsort(-S[i])[:3]
        h = max(inl(G[p], G[paths[j]]) for j in cand)
        best.append((S[i, cand[0]], h))
    b = np.array(best)
    print(f"{name}: {len(paths)} 張；最像那張的縮圖相關 中位數 {np.median(b[:, 0]):.2f}；"
          f"前 3 張裡最高的單應內點比例 中位數 {np.median(b[:, 1]):.2f}，>0.3 的佔 {np.mean(b[:, 1] > 0.3):.2f}，>0.5 佔 {np.mean(b[:, 1] > 0.5):.2f}")
    return b


def main():
    test = sorted((PROJ / "data" / "9_30_test_set" / "test" / "IR" / "image").glob("*.*"))
    ps = [p for p in test if is_pseudo_color(np.asarray(Image.open(p).convert("RGB")))]
    nn_stats("測試偽彩色", ps)
    gray_t = [p for p in test if p not in set(ps)]
    nn_stats("測試灰階（前 200 張）", gray_t[:200])
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    tr = PROJ / "data" / "9_16_train_set" / "train" / "IR" / "image"
    g = [r["frame_id"] for r in rows if r["group"] == rows[0]["group"]][:150]
    nn_stats(f"訓練 {rows[0]['group']} 組內", [tr / f"{f}.jpg" for f in g])


if __name__ == "__main__":
    main()
