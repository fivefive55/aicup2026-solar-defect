"""E36：做「彩色、像測試偽彩色」的 IR 訓練影像，讓 YOLO 學偽彩色上的熱點長相，推論時偽彩色直接用彩色（job_seg.py --keep-color）。

  python aug_pc.py     # data/yolo_seg/images/IRpc/*.jpg、labels/IRpc/、all_pc.txt／all_pc.yaml

做法（全部由程式從測試影像的像素統計算出，不看影像、不用任何測試標註）：
1. 測試偽彩色依最像的色表（ironbow／inferno，aug_ir.LUTS 最近色）分兩群；每群做一張「實測色表」：
   BT.601 亮度 0–255 每一級 → 該亮度所有像素 RGB 的中位數（缺的級數內插）。手寫色表和相機實際色表不同（11/24 三家討論），所以改用實測的。
2. 每張訓練 IR：隨機挑一張測試偽彩色 → 亮度分位數對應到那張（aug_qm.qmap，上限、偏亮都一樣）→ 用那張所屬色表上色。黑色維持黑。
標籤直接複製。亂數固定（seed 1）；已存在的檔案跳過。
"""
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from aug_ir import LUTS  # noqa: E402
from aug_qm import QS, bt601, qmap  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402

DATA = ROOT / "data" / "yolo_seg"
# 每張測試偽彩色的色表（本機 tools/palette_pick.py 判斷：ironbow 177、inferno 23；比 palette_of 的粗略判斷準）。檔案不在就用 palette_of。
_pf = DATA / "test_palette.csv"
PAL = dict(line.split(",")[:2] for line in _pf.read_text(encoding="utf-8").split()[1:]) if _pf.exists() else {}


def palette_of(rgb):
    px = rgb.reshape(-1, 3)[::37].astype(np.int32)
    px = px[px.max(1) > 8]
    best = None
    for cm, lut in LUTS.items():
        d = ((px[:, None, :] - lut[None].astype(np.int32)) ** 2).sum(-1).min(1).mean()
        if best is None or d < best[0]:
            best = (d, cm)
    return best[1]


def test_stats():
    cache = DATA / "test_pseudo_pc.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["Q"], list(z["pal"]), z["luts"].item()
    Q, pal, acc = [], [], {"ironbow": [], "inferno": []}
    for p in sorted((ROOT / "data" / "test" / "IR" / "image").glob("*.jpg")):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        if not is_pseudo_color(rgb):
            continue
        nb = rgb.max(axis=2) > 8
        y = bt601(rgb.astype(np.float32))
        Q.append(np.percentile(y[nb], QS))
        cm = PAL.get(p.name) or palette_of(rgb); pal.append(cm)
        acc[cm].append(np.concatenate([np.round(y[nb])[:, None], rgb[nb].astype(np.float32)], 1)[::5])
    luts = {}
    for cm, parts in acc.items():
        if not parts:
            luts[cm] = LUTS[cm]; continue
        A = np.concatenate(parts)
        lut = np.full((256, 3), np.nan, np.float32)
        for L in range(256):
            s = A[A[:, 0] == L]
            if len(s) >= 20:
                lut[L] = np.median(s[:, 1:], axis=0)
        for c in range(3):
            ok = ~np.isnan(lut[:, c])
            lut[:, c] = np.interp(np.arange(256), np.where(ok)[0], lut[ok, c])
        luts[cm] = np.clip(np.round(lut), 0, 255).astype(np.uint8)
    np.savez(cache, Q=np.array(Q, np.float32), pal=np.array(pal), luts=np.array(luts, dtype=object))
    return np.array(Q, np.float32), pal, luts


def make_copy(c, Q, pal, luts, srcs):
    """第 c 份上色（c=1 → IRpc，c≥2 → IRpc{c}），每份用不同亂數挑對應的測試影像。"""
    sub = "IRpc" if c == 1 else f"IRpc{c}"
    for s in ("images", "labels"):
        (DATA / s / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(c)
    n = 0
    for p in srcs:
        j = int(rng.integers(len(Q)))
        dst = DATA / "images" / sub / p.name
        if not dst.exists():
            rgb = np.asarray(Image.open(p).convert("RGB"))
            g = qmap(rgb, Q[j])[..., 0]
            col = luts[pal[j]][g]
            col[rgb.max(axis=2) <= 8] = 0
            tmp = dst.with_suffix(".tmp.jpg")
            Image.fromarray(col).save(tmp, quality=92)
            tmp.replace(dst)
            n += 1
        shutil.copy2(DATA / "labels" / "IR" / f"{p.stem}.txt", DATA / "labels" / sub / f"{p.stem}.txt")
    return sub, n


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--copies", type=int, default=1, help="每張訓練 IR 做幾份不同的上色（Opus 11/24 建議 3）")
    ap.add_argument("--oversample", type=int, default=1, help="含熱點的影像，上色版本在清單裡重複幾次")
    a = ap.parse_args()
    Q, pal, luts = test_stats()
    srcs = sorted((DATA / "images" / "IR").glob("*.jpg"))
    hot = {p.name for p in srcs if any(l.startswith("1 ") for l in
                                       (DATA / "labels" / "IR" / f"{p.stem}.txt").read_text(encoding="utf-8").splitlines())}
    lines = (DATA / "all.txt").read_text(encoding="utf-8").split()
    msg = []
    for c in range(1, a.copies + 1):
        sub, n = make_copy(c, Q, pal, luts, srcs)
        msg.append(f"{sub} 新做 {n}")
        for p in srcs:
            lines += [f"./images/{sub}/{p.name}"] * (a.oversample if p.name in hot else 1)
    tag = "" if (a.copies, a.oversample) == (1, 1) else f"{a.copies}x{a.oversample}"
    (DATA / f"all_pc{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (DATA / f"all_pc{tag}.yaml").write_text((DATA / "all.yaml").read_text(encoding="utf-8").replace("train: all.txt", f"train: all_pc{tag}.txt"),
                                             encoding="utf-8")
    print(f"{'、'.join(msg)}（各 {len(srcs)}）；含熱點影像 {len(hot)}；all_pc{tag} {len(lines)} 行；"
          f"測試偽彩色 {len(Q)} 張（{pal.count('ironbow')} ironbow／{pal.count('inferno')} inferno）", flush=True)


if __name__ == "__main__":
    main()
