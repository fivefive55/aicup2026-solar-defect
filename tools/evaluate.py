"""本機評分：照官方 kit README（author-kit_1012）第 5–8 節實作。

用法：
  python tools/evaluate.py --pred pred.json --gt-root data/9_16_train_set --images val_ids.txt [--text]

- pred.json：和正式提交同格式，但 key 是 train/EO/image/train_0001.jpg 這種訓練影像路徑。
- --images：只評這些影格（每行一個 frame_id，例如 train_0001），模擬 subset。
- 根因文字：正式的成因類別和參考描述不公開。本機用「GT 的 reason 所屬 group+label」當成因類別、
  該類所有訓練句當參考描述（--text 才算，需要 bert-score）。只能當參考，不會等於排行榜。
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

CLASSES = ("solar_panel", "hotspot", "crack")
ANOM = ("hotspot", "crack")


def to_poly(points):
    """README 3.1：2 點視為軸對齊矩形；3 點以上依序連成多邊形；不合法先 buffer(0)。"""
    try:
        if len(points) == 2:
            (x1, y1), (x2, y2) = points
            g = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        else:
            g = Polygon(points)
        if not g.is_valid:
            g = g.buffer(0)
        return g if g.area > 0 else None   # 無效多邊形：不得分、不配對，但計入分母
    except Exception:
        return None


def inter(a, b):
    if a is None or b is None:
        return 0.0
    return a.intersection(b).area


def iou(a, b):
    i = inter(a, b)
    if i <= 0:
        return 0.0
    return i / (a.area + b.area - i)


def tiou_image(gts, preds):
    """回傳 (sum r, sum s, n_gt, n_pred)，gts/preds 是同一張影像同一類別的多邊形 list（pred 可含 None）。"""
    sum_r = 0.0
    for g in gts:
        best_i, best_p = 0.0, None
        for p in preds:                     # 交集面積最大；同分取較前面的預測
            i = inter(g, p)
            if i > best_i:
                best_i, best_p = i, p
        if best_p is not None:
            sum_r += iou(g, best_p) * (best_i / g.area)

    scores, owner = [], []
    for p in preds:
        best_i, best_k = 0.0, None
        for k, g in enumerate(gts):         # 交集面積最大的 GT；同分取較前面的 GT
            i = inter(p, g)
            if i > best_i:
                best_i, best_k = i, k
        if best_k is None:
            scores.append(0.0)
            owner.append(None)
            continue
        others = [gts[k] for k in range(len(gts)) if k != best_k and inter(p, gts[k]) > 0]
        o = 0.0
        if others:
            o = p.intersection(unary_union(others)).difference(gts[best_k]).area / p.area
        scores.append(iou(p, gts[best_k]) * (1 - o))
        owner.append(best_k)

    best_for = {}                           # 重複偵測：同一個 GT 只留 s 最高的（同分取較前面）
    for j, k in enumerate(owner):
        if k is not None and (k not in best_for or scores[j] > scores[best_for[k]]):
            best_for[k] = j
    keep = set(best_for.values())
    sum_s = sum(s for j, s in enumerate(scores) if j in keep)
    return sum_r, sum_s, len(gts), len(preds)


def match_image(gts, preds):
    """README 第 6 節：IoU ≥ 0.5、依 IoU 由大到小貪婪一對一。回傳 [(gt_idx, pred_idx)]。"""
    pairs = []
    for gi, g in enumerate(gts):
        for pi, p in enumerate(preds):
            if p is None:
                continue
            v = iou(g, p)
            if v >= 0.5:
                pairs.append((-v, gi, pi))
    pairs.sort()
    used_g, used_p, out = set(), set(), []
    for _, gi, pi in pairs:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            out.append((gi, pi))
    return out


def load_gt(gt_root, frames, groups):
    """回傳 {image_key: [(label, poly, cause_id), ...]}。"""
    gt = {}
    for mod in ("EO", "IR"):
        for fid in frames:
            d = json.loads((gt_root / "train" / mod / "label" / f"{fid}.json").read_text(encoding="utf-8"))
            objs = []
            for s in d["shapes"]:
                cause = f"{groups.get(fid, '?')}:{s['label']}" if s["label"] in ANOM else None
                objs.append((s["label"], to_poly(s["points"]), cause, (s.get("reason") or "").strip()))
            gt[f"train/{mod}/image/{fid}.jpg"] = objs
    return gt


def evaluate(pred, gt, text_scorer=None, refs=None):
    acc = {c: [0.0, 0.0, 0, 0] for c in CLASSES}
    matched = []                            # (cause_id, reason)
    for key, gobjs in gt.items():
        pobjs = pred.get(key, [])
        for c in CLASSES:
            gs = [g for (lab, g, _, _) in gobjs if lab == c]
            ps = [to_poly(o["points"]) for o in pobjs if o["label"] == c]
            r, s, ng, np_ = tiou_image(gs, ps)
            a = acc[c]
            a[0] += r; a[1] += s; a[2] += ng; a[3] += np_
            if c in ANOM:
                gfull = [x for x in gobjs if x[0] == c]
                pfull = [o for o in pobjs if o["label"] == c]
                for gi, pi in match_image(gs, ps):
                    matched.append((gfull[gi][2], pfull[pi].get("reason")))
    f1c = {}
    for c, (sr, ss, ng, np_) in acc.items():
        if ng == 0 and np_ == 0:
            continue                         # 不列入平均
        R = sr / ng if ng else 0.0
        P = ss / np_ if np_ else 0.0
        f1c[c] = 2 * R * P / (R + P) if R + P > 0 else 0.0
    f1_tiou = sum(f1c.values()) / len(f1c) if f1c else 0.0

    res = {"F1_TIoU": f1_tiou, **{f"TIoU_{c}": f1c.get(c) for c in CLASSES},
           "n_matched_anomaly": len(matched),
           "n_gt_anomaly": sum(acc[c][2] for c in ANOM)}
    causes = sorted({x[2] for objs in gt.values() for x in objs if x[2]})
    res["causes_in_subset"] = causes
    if text_scorer is not None:
        per = defaultdict(list)
        for cause, reason in matched:
            if not isinstance(reason, str) or not reason.strip():
                per[cause].append(0.0)
                continue
            _, _, F = text_scorer.score([reason.strip()], [refs[cause]])
            v = F.item()
            per[cause].append(v if math.isfinite(v) else 0.0)
        m = {k: (sum(per[k]) / len(per[k]) if per[k] else None) for k in causes}
        res["text_mean_per_cause"] = m
        if not causes or any(v is None or v <= 0 for v in m.values()):
            raw = 0.0
        else:
            raw = len(causes) / sum(1 / v for v in m.values())
        res["text_raw"] = raw
        res["F1_TEXT"] = min(max((raw - 0.30) / 0.40, 0.0), 1.0)
        res["score"] = 0.7 * f1_tiou + 0.3 * res["F1_TEXT"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt-root", default="data/9_16_train_set")
    ap.add_argument("--groups", default="data/SolarDefectDataset_supplement/train_groups.csv")
    ap.add_argument("--images", help="每行一個 frame_id；不給就評全部訓練影格")
    ap.add_argument("--text", action="store_true", help="也算本機版 F1_TEXT（需要 bert-score）")
    a = ap.parse_args()

    groups = {}
    with open(a.groups, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            groups[row["frame_id"]] = row["group"]
    frames = ([l.strip() for l in open(a.images, encoding="utf-8") if l.strip()]
              if a.images else sorted(groups))
    gt = load_gt(Path(a.gt_root), frames, groups)
    pred = json.loads(Path(a.pred).read_text(encoding="utf-8"))

    scorer = refs = None
    if a.text:
        from bert_score import BERTScorer
        scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh",
                            rescale_with_baseline=True)
        # 參考描述：用全部訓練資料中同一成因類別的句子（本機近似，非官方）
        all_gt = load_gt(Path(a.gt_root), sorted(groups), groups)
        refs = defaultdict(set)
        for objs in all_gt.values():
            for lab, _, cause, reason in objs:
                if cause and reason:
                    refs[cause].add(reason)
        refs = {k: sorted(v) for k, v in refs.items()}

    res = evaluate(pred, gt, scorer, refs)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
