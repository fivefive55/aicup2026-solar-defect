"""5 折合併評分（完整流程）：每折用自己的 YOLO 預測框 + 沒看過該折的 hotspot 分類器，合併後算一次官方分數。

  python tools/eval_all_folds.py --preds results/5080_f1/out results/5080_f2/out   # 找得到哪幾折就評哪幾折
      [--clf clean] [--thr 0.5] [--text]

- 每折：results/.../val_pred_f{k}.json → apply_hotspot.relabel（模型 models/hotspot_{clf}_not{k}.pkl）。
- 合併：把各折的預測和 GT 合在一起，算一次 evaluate（調和平均要合併才算得出來，見主線「已做的決定」）。
- 也印每折自己的分數，用來檢查採用規則「沒有任何一折掉超過 0.01」。
"""
import argparse
import csv
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from apply_hotspot import relabel  # noqa: E402
from evaluate import evaluate, load_gt  # noqa: E402


def text_scorer():
    from bert_score import BERTScorer
    return BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True, help="放 val_pred_f*.json 的資料夾")
    ap.add_argument("--clf", default="clean", help="clean（E8）或 lr（E6）")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--panel-thr", type=float, default=0.3)
    ap.add_argument("--text", action="store_true")
    a = ap.parse_args()
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    groups = {r["frame_id"]: r["group"] for r in rows}
    reasons = json.loads((PROJ / "reports" / "reasons_hedge.json").read_text(encoding="utf-8"))
    found = {}
    for d in a.preds:
        for p in Path(d).glob("val_pred_f*.json"):
            found[p.stem.removeprefix("val_pred_f")] = p
    all_pred, all_gt, per = {}, {}, {}
    for k in sorted(found):
        frames = [r["frame_id"] for r in rows if r["fold"] == k]
        gt = load_gt(PROJ / "data" / "9_16_train_set", frames, groups)
        clf = pickle.load(open(PROJ / "models" / f"hotspot_{a.clf}_not{k}.pkl", "rb"))
        out, n_hot = relabel(json.loads(found[k].read_text(encoding="utf-8")), clf, a.thr, a.panel_thr, reasons)
        r = evaluate(out, gt)
        per[k] = r
        print(f"折{k}（{len(frames)} 影格）：F1_TIoU {r['F1_TIoU']:.4f}  panel {r['TIoU_solar_panel']}  "
              f"hotspot {r['TIoU_hotspot']}  crack {r['TIoU_crack']}  配對 {r['n_matched_anomaly']}/{r['n_gt_anomaly']}")
        all_pred.update(out)
        all_gt.update(gt)
    print(f"合併 {len(per)} 折：")
    refs = None
    sc = None
    if a.text:
        sc = text_scorer()
        full = load_gt(PROJ / "data" / "9_16_train_set", sorted(groups), groups)
        refs = defaultdict(set)
        for objs in full.values():
            for _, _, cause, reason in objs:
                if cause and reason:
                    refs[cause].add(reason)
        refs = {k: sorted(v) for k, v in refs.items()}
    r = evaluate(all_pred, all_gt, sc, refs)
    keys = ["F1_TIoU", "TIoU_solar_panel", "TIoU_hotspot", "TIoU_crack", "n_matched_anomaly", "n_gt_anomaly"]
    if a.text:
        keys += ["text_mean_per_cause", "text_raw", "F1_TEXT", "score"]
    print(json.dumps({k: r[k] for k in keys}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
