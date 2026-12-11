"""測試偽彩色的「上色方式」統計（只算數字，不看影像）：反推回色表位置（0–255）後，看非黑像素的分布和頂到最亮的比例。
對照：E27 的變形（aug_ir.render）用在訓練 IR 上的同樣統計、原始訓練灰階。
  python tools/pseudo_hist.py
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from aug_ir import render  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402
from self_train_test import invert_auto  # noqa: E402


def stats(g, nb):
    v = g[nb].astype(np.float32)
    p = np.percentile(v, [2, 50, 98])
    return [p[0], p[1], p[2], float((v >= 250).mean()), float((v <= 5).mean())]


def show(name, S):
    S = np.array(S)
    q = lambda c: " / ".join(f"{x:.2f}" if c >= 3 else f"{x:.0f}" for x in np.percentile(S[:, c], [10, 50, 90]))
    print(f"{name}（{len(S)} 張；10%/50%/90% 分位）\n  p2: {q(0)}\n  中位數: {q(1)}\n  p98: {q(2)}\n  頂到 ≥250 的像素比例: {q(3)}\n  ≤5 的像素比例: {q(4)}")


def main():
    from palette_pick import pick_palette
    T, names = [], []
    for p in sorted((PROJ / "data" / "9_30_test_set" / "test" / "IR" / "image").glob("*.*")):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        if is_pseudo_color(rgb):
            T.append(stats(invert_auto(rgb)[..., 0], rgb.max(axis=2) > 8))
            names.append((p.name, pick_palette(rgb)))
    show("測試偽彩色（反推色表位置）", T)
    # 每張測試偽彩色的上色參數（給校準考卷抽樣用）
    with open(PROJ / "results" / "test_pseudo_params.csv", "w", encoding="utf-8") as f:
        f.write("name,palette,p2,median,p98,sat250,dark5\n")
        for (n, cm), s in zip(names, T):
            f.write(f"{n},{cm}," + ",".join(f"{x:.4f}" for x in s) + "\n")
    rng = np.random.default_rng(0)
    A, G = [], []
    tr = sorted((PROJ / "data" / "9_16_train_set" / "train" / "IR" / "image").glob("*.jpg"))
    for p in tr[::5]:
        rgb = np.asarray(Image.open(p).convert("RGB"))
        nb = rgb.max(axis=2) > 8
        g = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
        G.append(stats(g, nb))
        # E27 的變形：先記下拉伸後的色表位置（render 內部），這裡重做同樣的拉伸
        gg = g.astype(np.float32)
        if rng.random() < 0.7 and nb.sum() > 50:
            q = rng.uniform(85, 99.5)
            lo, hi = np.percentile(gg[nb], [2, q])
            gg = (gg - lo) * 255.0 / max(hi - lo, 1.0)
        A.append(stats(np.clip(np.round(gg), 0, 255), nb))
    show("訓練原始灰階", G)
    show("E27 變形後（色表位置）", A)


if __name__ == "__main__":
    main()
