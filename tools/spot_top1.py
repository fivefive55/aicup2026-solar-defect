"""11/28 重新思考後的新規則（訓練折外驗證：有 GT 熱點的訓練灰階影像裡，熱點＝「模組內亮點對比 p99−平均」該張第 1 名，
G02 95%、G04 97%、G01 7/7；用 YOLO 折外預測框驗證，見 results/spot_train_oof.csv）。
測試灰階 IR（非偽彩色）每張取 spot 第 1 名改標 hotspot。直接在成品（已修框）上算，不需要 idx 對應。
  python tools/spot_top1.py --src submissions/solar_v69_prod600.json --out submissions/solar_v73_spot1.json
  --gap 10：只在第 1 名比第 2 名高 >10 的影像加
  --drop-old：灰階原本的 hotspot（舊 158＋保險 55）改回 panel（之後的成品用）
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from module_features import gray_of  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(PROJ / "submissions" / "solar_v69_prod600.json"))
ap.add_argument("--out", required=True)
ap.add_argument("--gap", type=float, default=-1)
ap.add_argument("--drop-old", action="store_true")
ap.add_argument("--groups", default="", help="只在最像這些訓練組的影像加（逗號分隔，例如 G01,G02,G03,G04；見 results/gray_scene_test.csv）")
a = ap.parse_args()
scene = pd.read_csv(PROJ / "results" / "gray_scene_test.csv").drop_duplicates("key").set_index("key").grp.to_dict()
allow = set(a.groups.split(",")) if a.groups else None
d = json.loads(Path(a.src).read_text(encoding="utf-8"))
pc = set(pd.read_csv(PROJ / "results" / "v25_pc_rank.csv").key.unique())
gray = sorted(k for k in d if "/IR/" in k and k not in pc)
hot = next(o for v in d.values() for o in v if o["label"] == "hotspot")
out = copy.deepcopy(d)
rows, old = [], 0
for k in gray:
    objs = out[k]
    if a.drop_old:
        for o in objs:
            if o["label"] == "hotspot":
                o["label"] = "solar_panel"; o.pop("reason", None); old += 1
    if len(objs) < 2:
        continue
    g = gray_of(np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB")))
    H, W = g.shape
    sp = []
    for o in objs:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.asarray(o["points"], np.int32)], 1)
        v = g[m > 0].astype(np.float32)
        sp.append(float(np.percentile(v, 99) - v.mean()) if v.size else -1e9)
    sp = np.array(sp); j = int(sp.argmax()); gap = float(sp[j] - np.sort(sp)[-2])
    rows.append({"key": k, "idx": j, "spot": sp[j], "gap": gap, "n": len(objs), "was_hot": objs[j]["label"] == "hotspot"})
    rows[-1]["grp"] = scene.get(k)
    if allow is not None and scene.get(k) not in allow:
        rows[-1]["gap"] = -1e9; continue
    if gap > a.gap and objs[j]["label"] != "hotspot":
        objs[j]["label"] = "hotspot"; objs[j]["reason"] = hot["reason"]
R = pd.DataFrame(rows)
R.to_csv(PROJ / "results" / f"spot_top1_{Path(a.out).stem}.csv", index=False)
add = R[(R.gap > a.gap) & ~R.was_hot]
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in out.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"灰階 {len(gray)} 張（可算 {len(R)}）；第 1 名原本就是 hotspot {int(R.was_hot.sum())}；新增 {len(add)} 片；舊灰階改回 panel {old} → {a.out}：{n}")
