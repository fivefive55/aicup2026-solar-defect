"""12/01 Fable：EO 裂紋 → IR 熱點跨模態對位（訓練 G04：破裂模組在 IR 標成 hotspot）。
1. 用訓練裡「EO 只有 1 個 crack、IR 只有 1 個 hotspot」的影格，擬合仿射：EO 正規化中心 → IR 正規化中心（最小平方）。
   對半交叉驗證：對到的 IR 模組是不是那個熱點。
2. 測試：成品裡 EO 有 crack 且 IR 是灰階的影格，把每個 crack 中心映到 IR，找最近模組；
   距離以「模組邊長＝sqrt(該張模組面積中位)」為單位，最近 < --near、第二近 > --second 才收。
3. --add：收到的模組改標 hotspot；--drop-other-gray：其餘灰階 hotspot 改回 panel（只留對位的）。只改標籤。
  python tools/crack_map.py --src submissions/solar_v86_v84add152.json --out submissions/solar_v87_crackadd.json --add
  python tools/crack_map.py --src ... --out submissions/solar_v88_crackonly.json --add --drop-other-gray
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out")
ap.add_argument("--add", action="store_true")
ap.add_argument("--drop-other-gray", action="store_true")
ap.add_argument("--near", type=float, default=0.4)
ap.add_argument("--second", type=float, default=0.6)
a = ap.parse_args()


def cen(pts):
    p = np.array(pts, float)
    return p.mean(0)


def area(pts):
    return abs(cv2.contourArea(np.array(pts, np.float32)))


def fit(X, Y):
    A = np.hstack([X, np.ones((len(X), 1))])
    M, *_ = np.linalg.lstsq(A, Y, rcond=None)
    return M


def apply(M, X):
    return np.hstack([X, np.ones((len(X), 1))]) @ M


# 1) 訓練擬合
root = PROJ / "data/9_16_train_set/train"
rows = list(csv.DictReader(open(PROJ / "data/folds.csv", encoding="utf-8")))
X, Y, frames = [], [], []
for r in rows:
    f = r["frame_id"]
    eo = json.loads((root / "EO/label" / f"{f}.json").read_text(encoding="utf-8"))
    ir = json.loads((root / "IR/label" / f"{f}.json").read_text(encoding="utf-8"))
    cr = [s for s in eo["shapes"] if s["label"] == "crack"]
    ho = [s for s in ir["shapes"] if s["label"] == "hotspot"]
    if len(cr) == 1 and len(ho) == 1:
        X.append(cen(cr[0]["points"]) / [eo["imageWidth"], eo["imageHeight"]])
        Y.append(cen(ho[0]["points"]) / [ir["imageWidth"], ir["imageHeight"]])
        mods = [s for s in ir["shapes"] if s["label"] in ("solar_panel", "hotspot")]
        frames.append((f, ir, mods))
X, Y = np.array(X), np.array(Y)
M = fit(X, Y)
res = np.abs(apply(M, X) - Y)
print(f"訓練擬合 {len(X)} 影格；殘差中位 x {np.median(res[:, 0]):.4f} y {np.median(res[:, 1]):.4f}")
# 對半交叉驗證（前後半）
h = len(X) // 2
ok = 0
for tr, te in [(slice(0, h), range(h, len(X))), (slice(h, None), range(0, h))]:
    Mi = fit(X[tr], Y[tr])
    for i in te:
        f, ir, mods = frames[i]
        p = apply(Mi, X[i:i + 1])[0] * [ir["imageWidth"], ir["imageHeight"]]
        j = int(np.argmin([np.linalg.norm(cen(s["points"]) - p) for s in mods]))
        ok += mods[j]["label"] == "hotspot"
print(f"對半交叉驗證：對到的模組是熱點 {ok}/{len(X)}")

# 2) 測試
d = json.loads(Path(a.src).read_text(encoding="utf-8"))
gray = set(pd.read_csv(PROJ / "results/dsup_gray_test.csv").key)
test = PROJ / "data/9_30_test_set"
R = []
for k, v in d.items():
    if "/EO/" not in k:
        continue
    ki = k.replace("/EO/", "/IR/")
    cr = [o for o in v if o["label"] == "crack"]
    if not cr or ki not in gray or not d[ki]:
        continue
    He, We = cv2.imdecode(np.fromfile(str(test / k), np.uint8), cv2.IMREAD_GRAYSCALE).shape
    Hi, Wi = cv2.imdecode(np.fromfile(str(test / ki), np.uint8), cv2.IMREAD_GRAYSCALE).shape
    mods = d[ki]
    mc = np.array([cen(o["points"]) for o in mods])
    unit = float(np.sqrt(np.median([area(o["points"]) for o in mods])))
    for c in cr:
        p = apply(M, (cen(c["points"]) / [We, He])[None])[0] * [Wi, Hi]
        dist = np.linalg.norm(mc - p, axis=1) / unit
        o = np.argsort(dist)
        R.append(dict(key=ki, idx=int(o[0]), near=float(dist[o[0]]), second=float(dist[o[1]]) if len(o) > 1 else 9.0,
                      n_mod=len(mods), inside=bool(0 <= p[0] <= Wi and 0 <= p[1] <= Hi),
                      label=mods[o[0]]["label"]))
R = pd.DataFrame(R)
acc = R[R.inside & (R.near < a.near) & (R.second > a.second)].drop_duplicates(["key", "idx"])
print(f"測試：灰階 crack 對位 {len(R)} 個；畫面內 {int(R.inside.sum())}；收 {len(acc)} 片（{acc.key.nunique()} 張）；"
      f"其中已是 hotspot {int((acc.label == 'hotspot').sum())}、panel {int((acc.label == 'solar_panel').sum())}")
print("模組數分布（收的）", acc.n_mod.value_counts().head(5).to_dict())
R.to_csv(PROJ / "results/crack_map_test.csv", index=False)

if a.out:
    hot = next(o for vv in d.values() for o in vv if o["label"] == "hotspot")
    keep = set(zip(acc.key, acc.idx))
    n_add = n_drop = 0
    if a.add:
        for k, i in keep:
            o = d[k][i]
            if o["label"] == "solar_panel":
                o["label"] = "hotspot"; o["reason"] = hot["reason"]; n_add += 1
    if a.drop_other_gray:
        for k in gray:
            for i, o in enumerate(d.get(k, [])):
                if o["label"] == "hotspot" and (k, i) not in keep:
                    o["label"] = "solar_panel"; o.pop("reason", None); n_drop += 1
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    n = {c: sum(o["label"] == c for vv in d.values() for o in vv) for c in ("solar_panel", "hotspot", "crack")}
    print(f"改標 hotspot {n_add}、灰階改回 panel {n_drop} → {a.out}：{n}")
