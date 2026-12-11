"""E2 連通塊基準：只靠「框外填黑」定位，不用任何模型。

非黑遮罩 → 閉運算 → 補洞 → 連通塊 → 四邊形，全部標成 solar_panel。
沒有訓練，所以可以直接在全部 1,046 組上算分。也統計「面積約為同張中位數 k 倍」的黏連塊。

用法：python tools/blob_baseline.py [--thr 10] [--close 3] [--split train|test] [--out pred.json]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate, load_gt  # noqa: E402
from upper_bound_geometry import quad  # noqa: E402

PROJ = Path(__file__).resolve().parent.parent


def blobs(img_path, thr, close, min_area):
    a = np.asarray(Image.open(img_path).convert("RGB"))     # cv2 讀不了中文路徑
    m = (a.max(axis=2) > thr).astype(np.uint8)
    if close > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # 只取外輪廓 = 補洞
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        out.append((cv2.contourArea(c), quad(c.reshape(-1, 2).astype(float))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=int, default=10)
    ap.add_argument("--close", type=int, default=3)
    ap.add_argument("--min-area", type=float, default=50)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out")
    a = ap.parse_args()

    if a.split == "train":
        img_root = PROJ / "data" / "9_16_train_set" / "train"
        with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
            groups = {r["frame_id"]: r["group"] for r in csv.DictReader(fh)}
        frames = sorted(groups)
    else:
        img_root = PROJ / "data" / "9_30_test_set" / "test"
        frames = sorted(p.stem for p in (img_root / "EO" / "image").glob("*.jpg"))

    pred, merged = {}, {"EO": [0, 0], "IR": [0, 0]}
    for mod in ("EO", "IR"):
        for f in frames:
            bs = blobs(img_root / mod / "image" / f"{f}.jpg", a.thr, a.close, a.min_area)
            pred[f"{a.split}/{mod}/image/{f}.jpg"] = [{"label": "solar_panel", "points": q} for _, q in bs]
            if bs:
                med = float(np.median([s for s, _ in bs]))
                merged[mod][0] += sum(1 for s, _ in bs if s > 1.6 * med)
                merged[mod][1] += len(bs)
    if a.out:
        Path(a.out).write_text(json.dumps(pred, allow_nan=False), encoding="utf-8")
    if a.split != "train":
        return

    lines = [f"# E2 連通塊基準（thr={a.thr}, close={a.close}, min_area={a.min_area}）", "",
             "全部標成 solar_panel；異常類別沒有預測，所以 hotspot、crack 的 F1 是 0。另外列「把異常 GT 也當成 solar_panel」的純幾何分數。", "",
             "| 子集 | 模態 | F1_TIoU（官方） | TIoU_solar_panel | 純幾何（類別不分） | GT 片數 | 預測片數 |",
             "|---|---|---|---|---|---|---|"]
    subsets = {"全部": frames}
    for g in sorted(set(groups.values())):
        subsets[g] = [f for f in frames if groups[f] == g]
    for sub, fs in subsets.items():
        gt_all = load_gt(PROJ / "data" / "9_16_train_set", fs, groups)
        for mod in ("EO", "IR"):
            gt = {k: v for k, v in gt_all.items() if f"/{mod}/" in k}
            pr = {k: pred[k] for k in gt}
            r = evaluate(pr, gt)
            gt_geo = {k: [("solar_panel", p, None, "") for (_, p, _, _) in v] for k, v in gt.items()}
            rg = evaluate(pr, gt_geo)
            n_gt = sum(len(v) for v in gt.values())
            n_pr = sum(len(v) for v in pr.values())
            lines.append(f"| {sub} | {mod} | {r['F1_TIoU']:.4f} | {r['TIoU_solar_panel']:.4f} | "
                         f"{rg['F1_TIoU']:.4f} | {n_gt} | {n_pr} |")
            print(sub, mod, round(r["F1_TIoU"], 4), round(rg["F1_TIoU"], 4), n_gt, n_pr, flush=True)
    lines += ["", f"黏連塊（面積 > 1.6 × 同張中位數）：EO {merged['EO'][0]}/{merged['EO'][1]}、IR {merged['IR'][0]}/{merged['IR'][1]}"]
    (PROJ / "reports" / "exp_E2_blob.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
