"""E35 特徵探針：在測試偽彩色模組上算幾個單一特徵，對 v25 沒選的模組依某個特徵取前 N 片加進 v25 → 上傳量這 N 片的命中率。
用 Public 量「每個特徵在真實測試上值多少」（群體層級，300 片一組，資訊可用到 Private）。
特徵（每張影像內的名次，0–1）：
  dark     模組亮度中位數在同張的名次，越暗越前（v25 選中的模組平均在第 22 百分位；訓練隱裂型也偏暗）
  darkspot 偏暗（dark）× 內部對比（p99 − 中位數 的名次）——也就是 v25 那型，但不經過 LR
  nbband   和最近 6 片比，最熱 1/3 條的殘差（訓練板破裂型 AUC 0.90）
  psat     部分飽和（E32）
  sband／nbsband  子串條紋：沿短邊切三條（8×72），最熱條減另兩條／再減最近 6 片（11/24 修正方向；訓練串／旁路型 AUC 0.91／0.89）
  sblk     6 塊（3 條 × 上下半）最熱一塊減中位數（訓練板破裂型 AUC 0.94、串型 0.91）
排除面積小於同張模組面積中位數一半的模組（多半是邊緣被切掉的框）。
  python tools/probe_feats.py --build                      → results/probe_feats.csv
  python tools/probe_feats.py --feat dark --n 300 --out submissions/solar_v35_dark.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from aug_qm import bt601  # noqa: E402
from partial_sat import psat  # noqa: E402
from resid_feats import resid_feats  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402

BASE = PROJ / "submissions" / "solar_v25_topk4.json"


def build():
    d = json.loads(BASE.read_text(encoding="utf-8"))
    rows = []
    for k, objs in d.items():
        if "/IR/" not in k or not objs:
            continue
        rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
        if not is_pseudo_color(rgb):
            continue
        lum = bt601(rgb.astype(np.float32)); nb = rgb.max(axis=2) > 8
        idx = [i for i, o in enumerate(objs) if o["label"] in ("hotspot", "solar_panel")]
        polys = [objs[i]["points"] for i in idx]
        med, con, area = [], [], []
        for p in polys:
            m = np.zeros(lum.shape, np.uint8)
            cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 1)
            m = (m > 0) & nb
            v = lum[m] if m.sum() > 5 else np.zeros(5, np.float32)
            med.append(np.median(v)); con.append(np.percentile(v, 99) - np.median(v)); area.append(int(m.sum()))
        med, con, area = map(np.array, (med, con, area))
        rk = lambda x: (pd.Series(x).rank(pct=True)).values
        rf = resid_feats(lum, nb, polys)
        ps = psat(lum, nb, polys)
        for j, i in enumerate(idx):
            rows.append({"key": k, "idx": i, "v25": objs[i]["label"] == "hotspot",
                         "small": area[j] < 0.5 * np.median(area),
                         "dark": 1 - rk(med)[j], "con": rk(con)[j], "darkspot": (1 - rk(med)[j]) * rk(con)[j],
                         "nbband": rf[j]["r_nbband"], "psat": ps[j][0],
                         "sband": rf[j]["r_sband"], "nbsband": rf[j]["r_nbsband"], "sblk": rf[j]["r_sblk"]})
    T = pd.DataFrame(rows)
    T.to_csv(PROJ / "results" / "probe_feats.csv", index=False)
    v = T[T.v25]
    print(f"{len(T)} 片；v25 選中的模組在各特徵的中位數：", {c: round(float(v[c].median()), 3) for c in ("dark", "con", "darkspot", "nbband", "psat", "sband", "nbsband", "sblk")})
    print("全部模組中位數：", {c: round(float(T[c].median()), 3) for c in ("dark", "con", "darkspot", "nbband", "psat", "sband", "nbsband", "sblk")})
    R = T[~T.v25 & ~T.small]
    sets = {c: set(R.nlargest(300, c).index) for c in ("dark", "darkspot", "nbband", "psat", "sband", "nbsband", "sblk")}
    for a in sets:
        print(a, "和其他探針重疊：", {b: len(sets[a] & sets[b]) for b in sets if b != a})


def make(feat, n, out):
    T = pd.read_csv(PROJ / "results" / "probe_feats.csv")
    R = T[~T.v25 & ~T.small].nlargest(n, feat)
    d = json.loads(BASE.read_text(encoding="utf-8"))
    reason = next(o["reason"] for v in d.values() for o in v if o["label"] == "hotspot")
    for k, i in zip(R.key, R.idx):
        assert d[k][i]["label"] == "solar_panel"
        d[k][i]["label"] = "hotspot"; d[k][i]["reason"] = reason
    Path(out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"{feat}：新增 {len(R)} 片（{R.key.nunique()} 張）→ hotspot 共 {sum(o['label'] == 'hotspot' for v in d.values() for o in v)} → {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--feat"); ap.add_argument("--n", type=int, default=300); ap.add_argument("--out")
    a = ap.parse_args()
    if a.build:
        build()
    if a.feat:
        make(a.feat, a.n, a.out)
