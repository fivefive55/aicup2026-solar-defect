"""E28 測試集版：偽彩色模組的排序 = 第二輪 LR 排名 ＋ 同批影像自我訓練 CNN 排名（平均），取前 K%，和 --src 原有 hotspot 取聯集。
流程和 self_train_test.py --topk 一樣，只多了 CNN 那一路（本機驗證：tools/cotrain_sim.py，reports/exp_E28_cotrain.md）。

  python tools/cotrain_test.py --src submissions/solar_v22_selftrain.json --topk 4 --seed-top 1 --out submissions/solar_v29_cotrain4.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
import hotspot_classifier as H  # noqa: E402
from cnn_hotspot import crops  # noqa: E402
from cotrain_sim import NEG_BOTTOM, predict, rank01, train_cnn  # noqa: E402
from module_features import FEATS, ROBUST_FEATS, module_feats  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=float, required=True)
    ap.add_argument("--seed-top", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--w-cnn", type=float, default=1.0, help="合併時 CNN 排名的權重（LR 為 1）")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = json.loads(Path(a.src).read_text(encoding="utf-8"))
    reason = next(o["reason"] for v in d.values() for o in v if o["label"] == "hotspot")
    first = pickle.load(open(PROJ / "models" / "hotspot_clean_all.pkl", "rb"))
    both = sorted(set(FEATS + ROBUST_FEATS))
    rows, Xf, Xb, Xc = [], [], [], []
    for k, objs in d.items():
        if "/IR/" not in k or not objs:
            continue
        rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
        if not is_pseudo_color(rgb):
            continue
        f = module_feats(rgb, [o["points"] for o in objs])
        gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
        c = crops(gray, rgb.max(axis=2) > 8, [np.asarray(o["points"], np.float32) for o in objs])
        for i, x in enumerate(f):
            rows.append((k, i))
            Xf.append([x[n] for n in FEATS]); Xb.append([x[n] for n in both])
        Xc.append(c)
    Xf, Xb, Xc = np.array(Xf), np.array(Xb), np.concatenate(Xc)
    logit = first.decision_function(Xf)
    hi = logit >= np.percentile(logit, 100 - a.seed_top)
    lo = logit <= np.percentile(logit, NEG_BOTTOM)
    s2 = H.make("lr").fit(np.vstack([Xb[hi], Xb[lo]]), np.r_[np.ones(hi.sum()), np.zeros(lo.sum())]).decision_function(Xb)
    keys = np.array([k for k, _ in rows])
    imgs = np.unique(keys)
    rng = np.random.default_rng(0)
    half = dict(zip(imgs, rng.permutation(len(imgs)) % 2))
    hv = np.array([half[k] for k in keys])
    sc = np.zeros(len(rows))
    for h in (0, 1):
        net = train_cnn(Xc, hi.astype(int), (hv != h) & (hi | lo), dev, rng, steps=a.steps)
        sc[hv == h] = predict(net, Xc[hv == h], dev)
    score = rank01(s2) + a.w_cnn * rank01(sc)
    top = np.zeros(len(rows), bool)
    top[np.argsort(-score)[:int(round(len(rows) * a.topk / 100))]] = True
    lrtop = np.zeros(len(rows), bool)
    lrtop[np.argsort(-s2)[:int(top.sum())]] = True
    old = np.array([d[k][i]["label"] == "hotspot" for k, i in rows])
    for (k, i), t in zip(rows, top):
        if t:
            d[k][i]["label"] = "hotspot"
            d[k][i]["reason"] = reason
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"偽彩色模組 {len(rows)} 片，種子 {int(hi.sum())}/{int(lo.sum())}；前 {a.topk}% = {int(top.sum())} 片，"
          f"和只用 LR 的前 {a.topk}% 重疊 {int((top & lrtop).sum())}；原有 {int(old.sum())}、新增 {int((top & ~old).sum())}"
          f" → 偽彩色 hotspot {int((top | old).sum())} → {a.out}")


if __name__ == "__main__":
    main()
