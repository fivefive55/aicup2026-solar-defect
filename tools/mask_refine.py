"""11/26：利用「標註框以外一律填黑」（官方 supplement README；train 與 test 一致）修正模組四邊形。
非黑區域 ≈ GT 模組聯集（訓練抽樣 IoU：IR 0.988、EO 0.994）。相鄰模組相連，無法單獨切出，但外框邊界是準的。
變體：
- clip：每個預測四邊形 ∩ 非黑區域，再擬合四邊形（只切掉伸到黑色的部分）
- part：非黑像素分給「所在／最近」的預測框（距離 ≤ dmax 像素），每框用分到的像素擬合四邊形（切掉＋補滿）
- 另可加 drop：框內非黑比例 < drop_thr 的框刪掉（框在黑色上一定不是 GT 模組）
只處理 solar_panel／hotspot／crack 的四邊形幾何，label、reason 不變。
  python tools/mask_refine.py eval            → 五折 OOF 的 panel F1（原版 vs 各變體，EO／IR 分開）
  python tools/mask_refine.py apply --src X.json --out Y.json --mode part [--drop 0.3]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import quad as fit_quad  # noqa: E402


def nonblack(img):
    return img.max(axis=2) > 8


def refine_image(img, objs, mode="part", dmax=None, drop=0.0, min_keep=0.5, ss=1, drel=None):
    """objs: list of dict(label, points, ...). 回傳新的 list（可能刪 panel 框）。
    ss：超取樣倍數（B2，保住共用邊的次像素）；drel：dmax＝max(2, drel×sqrt(模組面積中位數))（B2）。"""
    if not objs:
        return objs
    nb0 = nonblack(img)
    H0, W0 = nb0.shape
    a0s = [abs(cv2.contourArea(np.array(o["points"], np.float32))) for o in objs]
    if drel is not None:
        dmax = max(2.0, drel * float(np.sqrt(np.median(a0s))))
    elif dmax is None:
        dmax = max(2, int(round(0.004 * max(H0, W0))))   # IR 640 → 3 px；EO 1920 → 8 px
    if ss > 1:
        nb = cv2.resize(nb0.astype(np.uint8), (W0 * ss, H0 * ss), interpolation=cv2.INTER_NEAREST).astype(bool)
    else:
        nb = nb0
    H, W = nb.shape
    dmax = dmax * ss
    # 依面積由大到小畫，小框後畫（覆蓋），避免大框吞掉小框
    polys = [np.round(np.array(o["points"], np.float32) * ss).astype(np.int32) for o in objs]
    areas = [abs(cv2.contourArea(p.astype(np.float32))) for p in polys]
    lab = np.zeros((H, W), np.int32)
    for j in np.argsort(areas)[::-1]:
        cv2.fillPoly(lab, [polys[j]], int(j) + 1)
    if mode == "part":
        dist, (iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
        near = lab[iy, ix]
        lab = np.where((lab == 0) & (dist <= dmax), near, lab)
    lab = np.where(nb, lab, 0)
    out = []
    for j, o in enumerate(objs):
        m = (lab == j + 1).astype(np.uint8)
        a0 = max(areas[j], 1.0)
        frac = m.sum() / a0
        if drop and frac < drop and o["label"] == "solar_panel":   # 異常框永不刪（F1_TEXT 保護）
            continue
        if frac < min_keep:          # 分到的太少：保留原框（避免擬合出怪形狀）
            out.append(o)
            continue
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        q = np.array(fit_quad(c), np.float32) / ss
        o2 = dict(o)
        o2["points"] = [[float(x), float(y)] for x, y in q]
        out.append(o2)
    return out


def refine_all(sub, root, **kw):
    res = {}
    auto = kw.get("ss") in ("auto", "eo")
    eo_only = kw.get("ss") == "eo"
    for k, objs in sub.items():
        if auto:
            kw = dict(kw, ss=(1 if eo_only else 4) if "/IR/" in k else 2)
        p = root / k
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) if p.exists() else None   # cv2.imread 讀不了中文路徑
        res[k] = refine_image(img, objs, **kw) if img is not None else objs
    return res


def cmd_eval():
    from evaluate import evaluate, load_gt
    from postprocess import process
    rows = list(csv.DictReader(open(PROJ / "data" / "folds.csv", encoding="utf-8")))
    groups = {r["frame_id"]: r["group"] for r in rows}
    files = {"1": PROJ / "results/5080_f1/out/val_pred_f1.json"}
    for f in "2345":
        files[f] = PROJ / f"results/5080_pack2/out/val_pred_f{f}.json"
    hedge = json.loads((PROJ / "reports" / "reasons_hedge.json").read_text(encoding="utf-8"))
    thr = {"solar_panel": 0.3, "hotspot": 0.3, "crack": 0.3}
    root = PROJ / "data" / "9_16_train_set"
    import sys as _s
    from evaluate import to_poly, iou
    v2 = "--v2" in _s.argv
    if v2:   # B2：v62 設定 vs 超取樣 vs 依模組大小的 dmax
        variants = [("原版", None), ("part+drop(v62)", dict(mode="part", drop=0.3)),
                    ("+ssEO", dict(mode="part", drop=0.3, ss="eo"))] if "--eo" in _s.argv else [
                    ("原版", None), ("part+drop(v62)", dict(mode="part", drop=0.3)),
                    ("+ss", dict(mode="part", drop=0.3, ss="auto")),
                    ("+drel0.08", dict(mode="part", drop=0.3, drel=0.08)),
                    ("+ss+drel0.08", dict(mode="part", drop=0.3, ss="auto", drel=0.08)),
                    ("+ss+drel0.15", dict(mode="part", drop=0.3, ss="auto", drel=0.15))]
    else:
        variants = [("原版", None), ("clip", dict(mode="clip")), ("part", dict(mode="part")), ("part+drop0.3", dict(mode="part", drop=0.3))]
    cols = ["EO", "IR", "廣角", "hotIR", "crackEO"]
    tot = {n: {c: [] for c in cols} for n, _ in variants}

    def gt_relabel(pp, gt):
        """用 GT 指定類別（分類全對），只看幾何：預測框和 IoU 最高的 GT 同類（IoU ≥0.5），否則 panel。"""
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

    for f, p in files.items():
        frames = [r["frame_id"] for r in rows if r["fold"] == f]
        gt = load_gt(root, frames, groups)
        pp = process(json.loads(p.read_text(encoding="utf-8")), thr, hedge, 0.5)
        if v2:
            pp = gt_relabel(pp, gt)
        wide = {k for k, v in gt.items() if len(v) >= 40}
        for n, kw in variants:
            q = pp if kw is None else refine_all(pp, root, **kw)
            line = []
            for mod in ("EO", "IR"):
                g2 = {k: v for k, v in gt.items() if f"/{mod}/" in k}
                q2 = {k: v for k, v in q.items() if f"/{mod}/" in k}
                r = evaluate(q2, g2)
                tot[n][mod].append(r["TIoU_solar_panel"]); line.append(f"{mod} {r['TIoU_solar_panel']:.4f}")
                if mod == "EO" and v2 and r.get("TIoU_crack") is not None:
                    tot[n]["crackEO"].append(r["TIoU_crack"]); line.append(f"crackEO {r['TIoU_crack']:.4f}")
                if mod == "IR" and v2 and r.get("TIoU_hotspot") is not None:
                    tot[n]["hotIR"].append(r["TIoU_hotspot"]); line.append(f"hotIR {r['TIoU_hotspot']:.4f}")
            if wide:
                r = evaluate({k: q[k] for k in wide if k in q}, {k: gt[k] for k in wide})
                tot[n]["廣角"].append(r["TIoU_solar_panel"]); line.append(f"廣角 {r['TIoU_solar_panel']:.4f}")
            print(f"折{f} {n}: " + "  ".join(line), flush=True)
    print("各折平均：")
    for n, _ in variants:
        print(f"  {n}: " + "  ".join(f"{c} {np.mean(tot[n][c]):.4f}" for c in cols if tot[n][c]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--src"); ap.add_argument("--out")
    ap.add_argument("--mode", default="part"); ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--v2", action="store_true", help="eval：B2 變體＋廣角子集＋GT 類別的 hotspot")
    ap.add_argument("--eo", action="store_true", help="eval --v2 只比 v62 vs 只有 EO 超取樣")
    ap.add_argument("--ss", default="1", help="超取樣：1／auto（IR 4 倍、EO 2 倍）")
    ap.add_argument("--drel", type=float, default=None)
    a = ap.parse_args()
    if a.cmd == "eval":
        cmd_eval()
    else:
        sub = json.loads(Path(a.src).read_text(encoding="utf-8"))
        root = PROJ / "data" / "9_30_test_set"
        res = refine_all(sub, root, mode=a.mode, drop=a.drop, ss=(a.ss if a.ss in ("auto", "eo") else int(a.ss)), drel=a.drel)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        n0 = sum(len(v) for v in sub.values()); n1 = sum(len(v) for v in res.values())
        print(f"{a.src} → {a.out}：物件 {n0} → {n1}")


if __name__ == "__main__":
    main()
