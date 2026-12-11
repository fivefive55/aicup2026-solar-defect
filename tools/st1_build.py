"""ST1：用真實測試偽彩色影像做自我訓練資料（偵測器自我訓練第 1 輪）。全部由程式從我們自己的提交檔產生，不看影像、不用任何官方測試標註。

標籤來源（都是之前上傳量過命中率的集合，見 tools/yolo_check.py）：
  hotspot（類別 1）：v22 的偽彩色 hotspot（core 361 片，Public 反推命中率約 0.8）
  塗黑（不給標籤、也不當負例）：v25 新增 ext（約 0.55）、v26 新增 tail、v34 新增 rank——模糊地帶，PU 自我訓練要留緩衝區
  solar_panel（類別 0）：v25 其他所有偽彩色模組
影像保留彩色（配合 E36 彩色模型、job_seg.py --keep-color）。

  python tools/st1_build.py [--extra-black results/xxx.csv]
輸出 pack5080/st1/images/IRst1/*.jpg、labels/IRst1/*.txt、st1_list.txt（給伺服器接在 all_pc 清單後面）
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import is_pseudo_color  # noqa: E402

S = PROJ / "submissions"
OUT = PROJ / "pack5080" / "st1"


def hot(name):
    d = json.loads((S / name).read_text(encoding="utf-8"))
    return d, {(k, i) for k, v in d.items() for i, o in enumerate(v) if o["label"] == "hotspot"}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gray", action="store_true", help="ST1g：偽彩色轉 BT.601 灰階（和正式版推論相同），輸出 IRst1g")
    ap.add_argument("--round", type=int, default=1, help="第 N 輪（≥2 要給 --score）")
    ap.add_argument("--score", help="上一輪 yolo_check 的 csv（key, idx, grp, score）")
    ap.add_argument("--pos-th", type=float, default=0.5, help="上一輪分數 ≥ 這個 → 加進 hotspot")
    ap.add_argument("--buf-th", type=float, default=0.005, help="v25 沒選、上一輪分數 ≥ 這個但沒到 pos-th → 塗黑（緩衝區）")
    ap.add_argument("--extra-black", help="另外要塗掉的模組 csv（key, idx），例如任一新型訊號前 5%（Opus／Fable 11/24）")
    ap.add_argument("--fill", choices=["black", "median"], default="black", help="median：填這張影像的中位數顏色，不製造假暗塊（Gemini 11/24）")
    ap.add_argument("--tag", help="輸出資料夾名稱（預設 st<round>[g]）")
    a = ap.parse_args()
    global OUT
    tag = a.tag or (f"st{a.round}" + ("g" if a.gray else ""))
    extra = set()
    if a.extra_black:
        import pandas as pd
        E = pd.read_csv(a.extra_black)
        extra = {(k, int(i)) for k, i in zip(E.key, E.idx)}
    sub = "IR" + tag
    OUT = OUT.parent / tag
    prev = {}
    if a.round >= 2:
        import pandas as pd
        C = pd.read_csv(a.score)
        prev = {(k, int(i)): float(s) for k, i, s in zip(C.key, C.idx, C.score)}
    v25, H25 = hot("solar_v25_topk4.json")
    _, H22 = hot("solar_v22_selftrain.json")
    _, H26 = hot("solar_v26_topk6.json")
    _, H34 = hot("solar_v34_rankadd.json")
    for s in ("images", "labels"):
        (OUT / s / sub).mkdir(parents=True, exist_ok=True)
    n = {"img": 0, "hot": 0, "black": 0, "panel": 0}
    lst = []
    for k, objs in sorted(v25.items()):
        if "/IR/" not in k:
            continue
        img = Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB")
        if not is_pseudo_color(np.asarray(img)):
            continue
        if a.gray:
            r = np.asarray(img).astype(np.float32)
            y = (0.299 * r[..., 0] + 0.587 * r[..., 1] + 0.114 * r[..., 2]).round().clip(0, 255).astype(np.uint8)
            img = Image.fromarray(np.stack([y, y, y], axis=2))
        W, H = img.size
        arr = np.asarray(img)
        fill = (0, 0, 0) if a.fill == "black" else tuple(int(v) for v in np.median(arr[arr.max(axis=2) > 8], axis=0))
        draw = ImageDraw.Draw(img)
        lines = []
        for i, o in enumerate(objs):
            if o["label"] not in ("hotspot", "solar_panel"):
                continue
            key = (k, i)
            pts = [(float(x), float(y)) for x, y in o["points"]]
            if len(pts) == 2:
                (x1, y1), (x2, y2) = pts
                pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            ps = prev.get(key, 0.0)
            if key in H22 or ps >= a.pos_th:
                c = 1; n["hot"] += 1
            elif key in H25 or key in H26 or key in H34 or ps >= a.buf_th or key in extra:
                draw.polygon(pts, fill=fill); n["black"] += 1
                continue
            else:
                c = 0; n["panel"] += 1
            xy = " ".join(f"{min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f}" for x, y in pts)
            lines.append(f"{c} {xy}")
        name = Path(k).name.replace("test_", "st1_")
        img.save(OUT / "images" / sub / name, quality=95)
        (OUT / "labels" / sub / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        lst.append(f"./images/{sub}/{name}")
        n["img"] += 1
    (OUT / "st1_list.txt").write_text("\n".join(lst) + "\n", encoding="utf-8")
    print(f"ST1：偽彩色影像 {n['img']}，hotspot {n['hot']}、塗黑 {n['black']}、panel {n['panel']} → {OUT}")


if __name__ == "__main__":
    main()
