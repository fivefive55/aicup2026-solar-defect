"""評一折的模型預測：門檻掃描（只算 F1_TIoU），再用選定門檻 + 避險句算本機 F1_TEXT。

  python tools/eval_fold.py --pred results/5080_f1/out/val_pred_f1.json --fold 1 [--text]

注意：門檻只在一折上選，會偏向這一折的場景（第 1 折 = G04），最後要用 5 折合併再定。
"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from evaluate import evaluate, load_gt  # noqa: E402
from postprocess import process  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--text", action="store_true")
    a = ap.parse_args()
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    groups = {r["frame_id"]: r["group"] for r in rows}
    frames = [r["frame_id"] for r in rows if r["fold"] == a.fold]
    gt = load_gt(PROJ / "data" / "9_16_train_set", frames, groups)
    raw = json.loads(Path(a.pred).read_text(encoding="utf-8"))
    hedge = json.loads((PROJ / "reports" / "reasons_hedge.json").read_text(encoding="utf-8"))

    res = []
    for sp, an, nms in itertools.product((0.2, 0.3, 0.4, 0.5), (0.1, 0.2, 0.3, 0.4, 0.5), (0.3, 0.5)):
        thr = {"solar_panel": sp, "hotspot": an, "crack": an}
        r = evaluate(process(raw, thr, hedge, nms), gt)
        res.append((r["F1_TIoU"], sp, an, nms, r))
    res.sort(key=lambda t: -t[0])
    print("F1_TIoU  panel門檻 異常門檻 nms  | solar_panel hotspot crack")
    for f, sp, an, nms, r in res[:8]:
        print(f"{f:.4f}   {sp}      {an}     {nms}  | {r['TIoU_solar_panel']:.4f} {r['TIoU_hotspot']:.4f} {r['TIoU_crack']:.4f}")
    d = [x for x in res if (x[1], x[2], x[3]) == (0.3, 0.2, 0.5)][0]
    print(f"預設門檻（0.3／0.2／0.5）：{d[0]:.4f}  | {d[4]['TIoU_solar_panel']:.4f} {d[4]['TIoU_hotspot']:.4f} {d[4]['TIoU_crack']:.4f}")
    # 分模態
    best = res[0]
    thr = {"solar_panel": best[1], "hotspot": best[2], "crack": best[2]}
    pp = process(raw, thr, hedge, best[3])
    for mod in ("EO", "IR"):
        sub = {k: v for k, v in gt.items() if f"/{mod}/" in k}
        r = evaluate(pp, sub)
        print(f"{mod}：F1_TIoU {r['F1_TIoU']:.4f}  " + "  ".join(f"{c} {r.get('TIoU_' + c)}" for c in ("solar_panel", "hotspot", "crack")))
    if a.text:
        from bert_score import BERTScorer
        from collections import defaultdict
        scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True)
        all_gt = load_gt(PROJ / "data" / "9_16_train_set", sorted(groups), groups)
        refs = defaultdict(set)
        for objs in all_gt.values():
            for lab, _, cause, reason in objs:
                if cause and reason:
                    refs[cause].add(reason)
        refs = {k: sorted(v) for k, v in refs.items()}
        r = evaluate(pp, gt, scorer, refs)
        print(json.dumps({k: r[k] for k in ("F1_TIoU", "n_matched_anomaly", "n_gt_anomaly", "text_mean_per_cause",
                                            "text_raw", "F1_TEXT", "score")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
