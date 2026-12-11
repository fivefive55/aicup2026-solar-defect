"""E34 測試集版：偽彩色模組改用「排名不變特徵＋LR」（訓練＝全部訓練 IR 灰階，拿掉可疑漏標）排序，取前 K%。
灰階 IR、EO 和 --base 完全一樣；偽彩色的 hotspot 全部重排（不和舊的聯集），片數和 v25 一樣 → 直接比排序好壞。
  python tools/rank_test.py --base submissions/solar_v25_topk4.json --topk 4 --out submissions/solar_v33_rank4.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
import hotspot_classifier as H  # noqa: E402
from aug_qm import bt601  # noqa: E402
from rank_feats import ALLF, rank_feats  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--topk", type=float, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    susk = set(zip(sus.frame_id, sus.idx))
    G = pd.read_pickle(PROJ / "results" / "rankf_gray.pkl")
    G = G[[(f, i) not in susk for f, i in zip(G.frame_id, G.idx)]]
    clf = H.make("lr").fit(G[ALLF].values, G.y.values)
    d = json.loads(Path(a.base).read_text(encoding="utf-8"))
    reason = next(o["reason"] for v in d.values() for o in v if o["label"] == "hotspot")
    rows, X = [], []
    for k, objs in d.items():
        if "/IR/" not in k or not objs:
            continue
        rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
        if not is_pseudo_color(rgb):
            continue
        idx = [i for i, o in enumerate(objs) if o["label"] in ("hotspot", "solar_panel")]
        f = rank_feats(bt601(rgb.astype(np.float32)), rgb.max(axis=2) > 8, [objs[i]["points"] for i in idx])
        for i, x in zip(idx, f):
            rows.append((k, i)); X.append([x[c] for c in ALLF])
    s = clf.decision_function(np.array(X))
    n = int(round(len(rows) * a.topk / 100))
    top = np.zeros(len(rows), bool); top[np.argsort(-s)[:n]] = True
    old = np.array([d[k][i]["label"] == "hotspot" for k, i in rows])
    for (k, i), t in zip(rows, top):
        o = d[k][i]
        if t:
            o["label"] = "hotspot"; o["reason"] = reason
        elif o["label"] == "hotspot":
            o["label"] = "solar_panel"; o.pop("reason", None)
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pd.DataFrame({"key": [r[0] for r in rows], "idx": [r[1] for r in rows], "score": s, "v25": old}).to_csv(
        PROJ / "results" / "rank_test_scores.csv", index=False)
    print(f"偽彩色模組 {len(rows)}；前 {a.topk}% = {n} 片；和 base 的偽彩色 hotspot（{int(old.sum())}）重疊 {int((top & old).sum())}"
          f" → hotspot 共 {sum(o['label'] == 'hotspot' for v in d.values() for o in v)} → {a.out}")


if __name__ == "__main__":
    main()
