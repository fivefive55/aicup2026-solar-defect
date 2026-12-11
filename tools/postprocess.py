"""模型原始預測 → 可評分／可提交的格式。

- 每個遮罩多邊形轉成 4 點四邊形（E1：四邊形幾乎沒有損失，外接矩形會掉 0.06–0.08）。
- 依類別門檻過濾（--thr solar_panel=0.3,hotspot=0.2,crack=0.2）。
- EO 只留 solar_panel／crack，IR 只留 solar_panel／hotspot（kit README 第 4 節）。
- 同一片模組只送一個框：同模態內，IoU > --nms-iou 的框只留分數最高的（不分類別）。
- hotspot／crack 填入 --reasons 指定的句子（JSON：{"hotspot": "...", "crack": "..."}）。

用法：python tools/postprocess.py --pred runs/seg_fold1/val_pred.json --out pp.json [--thr ...] [--reasons r.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import iou, to_poly  # noqa: E402
from upper_bound_geometry import quad  # noqa: E402

ALLOWED = {"EO": {"solar_panel", "crack"}, "IR": {"solar_panel", "hotspot"}}


def parse_thr(s):
    out = {"solar_panel": 0.3, "hotspot": 0.2, "crack": 0.2}
    if s:
        for kv in s.split(","):
            k, v = kv.split("=")
            out[k] = float(v)
    return out


def process(pred, thr, reasons, nms_iou=0.5):
    out = {}
    for key, objs in pred.items():
        mod = key.split("/")[1]
        cand = []
        for o in objs:
            if o["label"] not in ALLOWED[mod] or o.get("score", 1.0) < thr[o["label"]]:
                continue
            q = quad(np.array(o["points"], dtype=float))
            g = to_poly(q)
            if g is None:
                continue
            cand.append((o.get("score", 1.0), o["label"], q, g))
        cand.sort(key=lambda t: -t[0])
        keep = []
        for c in cand:
            if all(iou(c[3], k[3]) <= nms_iou for k in keep):
                keep.append(c)
        res = []
        for s, lab, q, _ in keep:
            item = {"label": lab, "points": [[float(x), float(y)] for x, y in q]}
            if lab in ("hotspot", "crack"):
                item["reason"] = reasons.get(lab, "")
            res.append(item)
        out[key] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr")
    ap.add_argument("--nms-iou", type=float, default=0.5)
    ap.add_argument("--reasons")
    a = ap.parse_args()
    reasons = json.loads(Path(a.reasons).read_text(encoding="utf-8")) if a.reasons else {}
    pred = json.loads(Path(a.pred).read_text(encoding="utf-8"))
    out = process(pred, parse_thr(a.thr), reasons, a.nms_iou)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("完成：", a.out, sum(len(v) for v in out.values()), "個框")


if __name__ == "__main__":
    main()
