"""E29 測試集版：v25 的偽彩色排序（第二輪 LR）＋跨影像分數平滑（seq_smooth.py），取前 K%，和 --src 原有 hotspot 聯集。
  python tools/seq_test.py --src submissions/solar_v22_selftrain.json --topk 4 --w 1 --out submissions/solar_v30_seq4.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
import hotspot_classifier as H  # noqa: E402
from module_features import FEATS, ROBUST_FEATS, module_feats  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402
from self_train_test import NEG_BOTTOM, SEED_TOP, invert_auto  # noqa: E402
from seq_smooth import CFG, build_links, smooth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=float, required=True)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--invert", action="store_true", help="對齊用色表反推的灰階（特徵仍用 BT.601，和 v25 一樣）")
    ap.add_argument("--feat", default="orb", choices=["orb", "sift"])
    ap.add_argument("--ncand", type=int, default=5)
    a = ap.parse_args()
    CFG.update(feat=a.feat, ncand=a.ncand)
    d = json.loads(Path(a.src).read_text(encoding="utf-8"))
    reason = next(o["reason"] for v in d.values() for o in v if o["label"] == "hotspot")
    first = pickle.load(open(PROJ / "models" / "hotspot_clean_all.pkl", "rb"))
    both = sorted(set(FEATS + ROBUST_FEATS))
    keys, grays, polys, Xf, Xb = [], [], [], [], []
    for k, objs in d.items():
        if "/IR/" not in k or not objs:
            continue
        rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
        if not is_pseudo_color(rgb):
            continue
        f = module_feats(rgb, [o["points"] for o in objs])
        keys.append(k)
        grays.append(invert_auto(rgb)[..., 0] if a.invert else np.clip(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2], 0, 255).astype(np.uint8))
        polys.append([np.asarray(o["points"], np.float32) for o in objs])
        Xf += [[x[n] for n in FEATS] for x in f]; Xb += [[x[n] for n in both] for x in f]
    Xf, Xb = np.array(Xf), np.array(Xb)
    logit = first.decision_function(Xf)
    hi = logit >= np.percentile(logit, 100 - SEED_TOP)
    lo = logit <= np.percentile(logit, NEG_BOTTOM)
    s2 = H.make("lr").fit(np.vstack([Xb[hi], Xb[lo]]), np.r_[np.ones(hi.sum()), np.zeros(lo.sum())]).decision_function(Xb)
    cuts = np.cumsum([0] + [len(p) for p in polys])
    sc = [s2[cuts[i]:cuts[i + 1]] for i in range(len(polys))]
    links, npairs = build_links(grays, polys)
    cover = sum(len({x for x, _, _ in L}) for L in links) / len(s2)
    sm = np.concatenate(smooth(sc, links, a.w))
    n = int(round(len(s2) * a.topk / 100))
    top = np.zeros(len(s2), bool); top[np.argsort(-sm)[:n]] = True
    base = np.zeros(len(s2), bool); base[np.argsort(-s2)[:n]] = True
    rows = [(k, i) for k, p in zip(keys, polys) for i in range(len(p))]
    old = np.array([d[k][i]["label"] == "hotspot" for k, i in rows])
    for (k, i), t in zip(rows, top):
        if t:
            d[k][i]["label"] = "hotspot"
            d[k][i]["reason"] = reason
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"偽彩色 {len(keys)} 張、模組 {len(s2)} 片；配對成功影像對 {npairs}、有對應的模組 {cover:.2f}；"
          f"前 {a.topk}% = {n} 片，和不平滑的前 {a.topk}% 重疊 {int((top & base).sum())}；原有 {int(old.sum())}、新增 {int((top & ~old).sum())}"
          f" → 偽彩色 hotspot {int((top | old).sum())} → {a.out}")


if __name__ == "__main__":
    main()
