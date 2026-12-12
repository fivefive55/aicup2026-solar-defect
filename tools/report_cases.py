"""報告陸.4 案例：5 折驗證（v8 設定：各折 YOLO 框＋沒看過該折的 sceneclean 分類器），逐張統計異常的命中／誤報／漏抓。

  python tools/report_cases.py stats              → reports/figs/case_stats.csv
  python tools/report_cases.py draw <key> <out.png> [--title 文字]

只用訓練集的驗證折，不用測試影像。
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from apply_hotspot import image_path, relabel  # noqa: E402
from evaluate import load_gt, match_image, to_poly  # noqa: E402

FIGS = PROJ / "reports" / "figs"
PRED = {"1": PROJ / "results/5080_f1/out/val_pred_f1.json"}
PRED.update({k: PROJ / f"results/5080_pack2/out/val_pred_f{k}.json" for k in "2345"})
CACHE = FIGS / "val_v8_pred.json"


def rows():
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build():
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    rs = rows()
    reasons = json.loads((PROJ / "reports" / "reasons_hedge.json").read_text(encoding="utf-8"))
    allp = {}
    for k, p in PRED.items():
        clf = pickle.load(open(PROJ / "models" / f"hotspot_sceneclean_not{k}.pkl", "rb"))
        clfp = pickle.load(open(PROJ / "models" / f"hotspot_clean_not{k}.pkl", "rb"))
        out, _ = relabel(json.loads(p.read_text(encoding="utf-8")), clf, 0.5, 0.3, reasons, clfp)
        allp.update(out)
    FIGS.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(allp, ensure_ascii=False), encoding="utf-8")
    return allp


def gt_all():
    rs = rows()
    groups = {r["frame_id"]: r["group"] for r in rs}
    return load_gt(PROJ / "data" / "9_16_train_set", sorted(groups), groups), {r["frame_id"]: r for r in rs}


def stats():
    pred = build()
    gt, meta = gt_all()
    out = []
    for key, gobjs in gt.items():
        fid = Path(key).stem
        mod = key.split("/")[1]
        pobjs = pred.get(key, [])
        for lab in ("hotspot", "crack", "solar_panel"):
            g = [o[1] for o in gobjs if o[0] == lab]
            p = [to_poly(o["points"]) for o in pobjs if o["label"] == lab]
            m = match_image(g, p) if g and p else []
            if not g and not p:
                continue
            out.append(dict(key=key, fid=fid, mod=mod, group=meta[fid]["group"], fold=meta[fid]["fold"], label=lab,
                            n_gt=len(g), n_pred=len(p), tp=len(m), fp=len(p) - len(m), fn=len(g) - len(m)))
    with open(FIGS / "case_stats.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("寫出", FIGS / "case_stats.csv", len(out))


def draw(key, dst, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DFKai-SB", "sans-serif"]
    pred = build()
    gt, _ = gt_all()
    img = np.asarray(Image.open(image_path(key)).convert("RGB"))
    h, w = img.shape[:2]
    fig, ax = plt.subplots(1, 2, figsize=(12, 12 * h / w / 2 + 0.9))
    col = {"solar_panel": "#4fc3f7", "hotspot": "#ff1744", "crack": "#ffea00"}
    for a, objs, name in ((ax[0], [(o[0], o[1]) for o in gt[key]], "標註（GT）"),
                          (ax[1], [(o["label"], to_poly(o["points"])) for o in pred.get(key, [])], "預測")):
        a.imshow(img)
        for lab, poly in objs:
            if poly is None:
                continue
            xy = np.asarray(poly.exterior.coords)
            lw = 2.2 if lab != "solar_panel" else 0.6
            a.add_patch(Polygon(xy, closed=True, fill=False, edgecolor=col[lab], linewidth=lw))
        a.set_title(name, fontsize=12)
        a.axis("off")
    if title:
        fig.suptitle(title, fontsize=11, y=0.02, va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(dst, dpi=150)
    print("寫出", dst)


if __name__ == "__main__":
    if sys.argv[1] == "stats":
        stats()
    else:
        draw(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")
