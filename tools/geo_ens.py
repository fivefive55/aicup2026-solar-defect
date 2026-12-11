"""11/29 框形集成（只改框的形狀，不改框的數量、順序、類別）。
對「基準模型」的每個框，找其他模型（或翻轉 TTA）IoU ≥ --match 的框，在局部區域把這些多邊形做像素投票
（票數 ≥ ceil(frac×M)，M＝基準＋配到的框數），取最大輪廓擬合四邊形；沒配到的框照舊。
再照正式流程修框（refine_all part、drop 0.3、ss eo），比較 panel TIoU（EO／IR）和 GT 類別下的 IR hotspot（只看幾何）。

  驗證（訓練第 1 折折外）：
  python tools/geo_ens.py eval --fold 1 --base results/5080_f1/out/val_pred_f1.json --others A.json B.json [--frac 0.5]
  套用（測試，之後做）：apply --src 成品.json --others 測試預測... --out 新成品.json
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from evaluate import evaluate, iou, load_gt, to_poly  # noqa: E402
from mask_refine import refine_all  # noqa: E402
from postprocess import process  # noqa: E402
from seg_utils import quad as fit_quad  # noqa: E402

THR = {"solar_panel": 0.3, "hotspot": 0.3, "crack": 0.3}


def ens_image(base, others, match=0.5, frac=0.5, ss=4):
    """base: list of obj；others: list of list of obj（同一張影像、其他模型）。回傳新 list（只改 points）。"""
    oth_polys = [[(o, to_poly(o["points"])) for o in L] for L in others]
    out, n_changed = [], 0
    for o in base:
        p = to_poly(o["points"])
        group = [np.asarray(o["points"], np.float64)]
        if p is not None:
            for L in oth_polys:
                best, bi = None, match
                for o2, p2 in L:
                    if p2 is None:
                        continue
                    v = iou(p, p2)
                    if v >= bi:
                        best, bi = o2, v
                if best is not None:
                    group.append(np.asarray(best["points"], np.float64))
        if len(group) == 1:
            out.append(o); continue
        allp = np.concatenate(group)
        x0, y0 = np.floor(allp.min(0)) - 2
        x1, y1 = np.ceil(allp.max(0)) + 2
        W, H = int((x1 - x0) * ss) + 1, int((y1 - y0) * ss) + 1
        acc = np.zeros((H, W), np.uint8)
        for g in group:
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round((g - [x0, y0]) * ss).astype(np.int32)], 1)
            acc += m
        need = max(1, math.ceil(frac * len(group) - 1e-9))
        m = (acc >= need).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            out.append(o); continue
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        q = np.array(fit_quad(c), np.float32) / ss + np.array([x0, y0], np.float32)
        o2 = dict(o); o2["points"] = [[float(x), float(y)] for x, y in q]
        out.append(o2); n_changed += 1
    return out, n_changed


def ens_all(base, others, **kw):
    res, n = {}, 0
    for k, objs in base.items():
        res[k], c = ens_image(objs, [O.get(k, []) for O in others], **kw)
        n += c
    return res, n


def gt_relabel(pp, gt):
    """預測框類別改成 IoU 最高的 GT 類別（≥0.5），否則 panel：只看幾何（同 mask_refine.py eval --v2）。"""
    out = {}
    for k, objs in pp.items():
        gs = [(l, g) for (l, g, *_) in gt.get(k, [])]
        new = []
        for o in objs:
            p = to_poly(o["points"]); lab = "solar_panel"
            if p is not None and gs:
                best = max(gs, key=lambda t: iou(t[1], p))
                if iou(best[1], p) >= 0.5:
                    lab = best[0]
            o2 = dict(o); o2["label"] = lab; new.append(o2)
        out[k] = new
    return out


def score(q, gt):
    line = {}
    for mod in ("EO", "IR"):
        g2 = {k: v for k, v in gt.items() if f"/{mod}/" in k}
        r = evaluate({k: v for k, v in q.items() if f"/{mod}/" in k}, g2)
        line[f"panel{mod}"] = r["TIoU_solar_panel"]
        if mod == "IR" and r.get("TIoU_hotspot") is not None:
            line["hotIR"] = r["TIoU_hotspot"]
    r = evaluate(q, gt)
    line["panel"] = r["TIoU_solar_panel"]
    return line


def cmd_eval(a):
    rows = list(csv.DictReader(open(PROJ / "data" / "folds.csv", encoding="utf-8")))
    groups = {r["frame_id"]: r["group"] for r in rows}
    frames = [r["frame_id"] for r in rows if r["fold"] == a.fold]
    root = PROJ / "data" / "9_16_train_set"
    gt = load_gt(root, frames, groups)
    hedge = json.loads((PROJ / "reports" / "reasons_hedge.json").read_text(encoding="utf-8"))
    load = lambda f: gt_relabel(process(json.loads(Path(f).read_text(encoding="utf-8")), THR, hedge, 0.5), gt)
    base = load(a.base)
    others = [load(f) for f in a.others]
    print(f"第 {a.fold} 折：{len(gt)} 張；基準 {a.base}；其他 {len(others)} 個")
    for name, q in [("基準", base)] + [(f"其他{i + 1}", o) for i, o in enumerate(others)]:
        print(f"  {name}（未修框）：", {k: round(v, 4) for k, v in score(q, gt).items()}, flush=True)
    variants = [("基準", base, 0)]
    for frac in a.frac:
        e, n = ens_all(base, others, match=a.match, frac=frac)
        variants.append((f"集成 frac={frac}", e, n))
    for name, q, n in variants:
        r0 = score(q, gt)
        r1 = score(refine_all(q, root, mode="part", drop=0.3, ss="eo"), gt)
        print(f"{name}（改形 {n} 框）未修框 " + " ".join(f"{k} {v:.4f}" for k, v in r0.items()) +
              " ｜修框後 " + " ".join(f"{k} {v:.4f}" for k, v in r1.items()), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval"])
    ap.add_argument("--fold", default="1")
    ap.add_argument("--base", required=True)
    ap.add_argument("--others", nargs="+", required=True)
    ap.add_argument("--match", type=float, default=0.5)
    ap.add_argument("--frac", type=float, nargs="+", default=[0.5])
    a = ap.parse_args()
    cmd_eval(a)


if __name__ == "__main__":
    main()
