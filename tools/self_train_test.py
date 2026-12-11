"""E21 自我訓練套到測試集的偽彩色 IR（全自動，不看影像、不人工標註）。

  python tools/self_train_test.py --src submissions/solar_v10_all100.json --out submissions/solar_v22_selftrain.json

- 模組框：沿用 --src（v10）的 IR 模組框；只重新判斷**偽彩色**影像上的 hotspot，灰階和 EO 完全不動。
- 第一輪：hotspot_clean_all（FEATS）對所有偽彩色模組打 logit。
- 種子：logit 前 SEED_TOP%（0.5%）當熱點、後 70% 當正常（設定來自 E20 模擬裡最好的一格，沒有在 Public 上調）。
- 第二輪：只用種子、在測試偽彩色模組的特徵（FEATS＋ROBUST_FEATS）上訓練 LR，門檻 0.5。
- 規則：比賽只禁止「人工」標註、修改、調整測試資料和預測（規則頁原文），這裡全自動；報告要揭露。
"""
import argparse
import json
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
import pickle  # noqa: E402

SEED_TOP = 0.5
NEG_BOTTOM = 70


def invert_auto(rgb):
    """E26：在 ironbow、inferno 兩個色表裡挑平均距離最小的，把每個顏色換成最近色表格的位置（全自動）。"""
    from pseudo_stress import lut_of
    flat = rgb.reshape(-1, 3).astype(np.int32)
    code = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    uc, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
    cols = np.stack([(uc >> 16) & 255, (uc >> 8) & 255, uc & 255], 1)
    keep = cols.max(1) > 8
    best = None
    for cm in ("ironbow", "inferno"):
        lut = lut_of(cm).astype(np.int32)
        d = ((cols[:, None, :] - lut[None]) ** 2).sum(-1)
        idx = d.argmin(1)
        err = float((np.sqrt(d[np.arange(len(cols)), idx]) * cnt)[keep].sum() / max(cnt[keep].sum(), 1))
        if best is None or err < best[0]:
            best = (err, idx)
    g = best[1].astype(np.uint8)[inv.ravel()].reshape(rgb.shape[:2])
    g[rgb.max(axis=2) <= 8] = 0
    return np.repeat(g[..., None], 3, axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-top", type=float, default=SEED_TOP)
    ap.add_argument("--invert", action="store_true",
                    help="E26：偽彩色先照最像的色表（ironbow／inferno）反推回 0–255 的位置，再算特徵（取代 BT.601）")
    ap.add_argument("--topk", type=float, default=None,
                    help="E24：第二輪改成依排名取偽彩色模組前 K%%，而且保留 --src 原有的 hotspot（聯集）")
    a = ap.parse_args()
    d = json.loads(Path(a.src).read_text(encoding="utf-8"))
    reason = next(o["reason"] for v in d.values() for o in v if o["label"] == "hotspot")
    first = pickle.load(open(PROJ / "models" / "hotspot_clean_all.pkl", "rb"))
    both = sorted(set(FEATS + ROBUST_FEATS))
    rows = []   # (key, idx, FEATS 向量, both 向量)
    for k, objs in d.items():
        if "/IR/" not in k or not objs:
            continue
        rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
        if not is_pseudo_color(rgb):
            continue
        if a.invert:
            rgb = invert_auto(rgb)
        f = module_feats(rgb, [o["points"] for o in objs])
        for i, x in enumerate(f):
            rows.append((k, i, [x[c] for c in FEATS], [x[c] for c in both]))
    Xf = np.array([r[2] for r in rows])
    Xb = np.array([r[3] for r in rows])
    logit = first.decision_function(Xf)
    hi = logit >= np.percentile(logit, 100 - a.seed_top)
    lo = logit <= np.percentile(logit, NEG_BOTTOM)
    clf = H.make("lr").fit(np.vstack([Xb[hi], Xb[lo]]), np.r_[np.ones(hi.sum()), np.zeros(lo.sum())])
    p2 = clf.predict_proba(Xb)[:, 1]
    before = sum(o["label"] == "hotspot" for r in rows for o in [d[r[0]][r[1]]])
    if a.topk is not None:
        s2 = clf.decision_function(Xb)
        top = np.zeros(len(rows), bool)
        top[np.argsort(-s2)[:int(round(len(rows) * a.topk / 100))]] = True
        old = np.array([d[k][i]["label"] == "hotspot" for k, i, _, _ in rows])
        for (k, i, _, _), t in zip(rows, top):
            if t:
                d[k][i]["label"] = "hotspot"
                d[k][i]["reason"] = reason
        Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"偽彩色模組 {len(rows)} 片；前 {a.topk}% = {int(top.sum())} 片；原有 {int(old.sum())}、"
              f"保留 {int(old.sum())}、新增 {int((top & ~old).sum())}、撤回 0 → 偽彩色 hotspot {int((top | old).sum())} → {a.out}")
        return
    for (k, i, _, _), p in zip(rows, p2):
        o = d[k][i]
        if p > 0.5:
            o["label"] = "hotspot"
            o["reason"] = reason
        elif o["label"] == "hotspot":
            o["label"] = "solar_panel"
            o.pop("reason", None)
    after = int((p2 > 0.5).sum())
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"偽彩色模組 {len(rows)} 片；種子：熱點 {int(hi.sum())}、正常 {int(lo.sum())}；"
          f"偽彩色 hotspot {before} → {after}；兩輪都判 hotspot 的 {int(((logit > 0) & (p2 > 0.5)).sum())} → {a.out}")


if __name__ == "__main__":
    main()
