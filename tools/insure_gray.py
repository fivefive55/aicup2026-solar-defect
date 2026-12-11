"""11/26 F1_TEXT 保險片：v53 底，把 dsup-灰階（tools/dsup_gray.py）排名最高、v53 還沒選的灰階 IR 模組改標 hotspot（同一句理由），
再做修框（part、drop 0.3、只 EO 超取樣＝v64 的設定；修框只刪 panel，不會刪到保險片）。
  python tools/insure_gray.py --n 25 --out submissions/solar_v65_ins25.json
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from mask_refine import refine_all  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--no-refine", action="store_true")
ap.add_argument("--cap", type=int, default=2, help="每張最多幾片保險片")
ap.add_argument("--base", default=str(PROJ / "submissions" / "solar_v53_dsup.json"),
                help="底稿（成品用 v47＋dsup 改標、不刪框的版本；灰階影像的框要和 v53 相同）")
ap.add_argument("--only-insurance", action="store_true", help="探針 A：灰階舊 158 片全改回 panel，只留保險片")
ap.add_argument("--consensus", type=int, default=0, help="探針 B：灰階只留舊 158 ∩ dsup 前 N，不加保險片")
a = ap.parse_args()
d = json.loads(Path(a.base).read_text(encoding="utf-8"))
_v53 = json.loads((PROJ / "submissions" / "solar_v53_dsup.json").read_text(encoding="utf-8"))
# 灰階 IR 的框順序必須和 v53 相同（dsup_gray 的 idx 對應 v53）
assert all([o["points"] for o in d[k]] == [o["points"] for o in _v53[k]]
           for k in set(pd.read_csv(PROJ / "results" / "dsup_gray_test.csv").key)), "灰階影像的框和 v53 不同"
S = pd.read_csv(PROJ / "results" / "dsup_gray_test.csv")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
# Fable 11/26：排除邊緣殘框（面積 < 同張中位數一半）、模組數 < 6 的影像；每張最多 2 片（分散到更多張）
area = {(k, i): abs(cv2.contourArea(np.array(o["points"], np.float32))) for k, v in d.items() for i, o in enumerate(v)}
med = {k: float(np.median([area[(k, i)] for i in range(len(v))])) for k, v in d.items() if v}
S = S[~S.in_v53]
S = S[[len(d[k]) >= 6 and area[(k, i)] >= 0.5 * med[k] for k, i in zip(S.key, S.idx)]]
S = S[S.groupby("key").cumcount() < a.cap].head(a.n)
hot = next(o for v in d.values() for o in v if o["label"] == "hotspot")
out = copy.deepcopy(d)
full = pd.read_csv(PROJ / "results" / "dsup_gray_test.csv")
old = full[full.in_v53]
if a.only_insurance or a.consensus:
    keep = set()
    if a.consensus:
        keep = set(zip(full.head(a.consensus).query("in_v53").key, full.head(a.consensus).query("in_v53").idx))
        S = S.iloc[0:0]
    for k, i in zip(old.key, old.idx):
        if (k, i) not in keep:
            o = out[k][i]; assert o["label"] == "hotspot"
            o["label"] = "solar_panel"; o.pop("reason", None)
    print(f"灰階舊 158 片：留 {len(keep)}、改回 panel {len(old) - len(keep)}")
for k, i in zip(S.key, S.idx):
    o = out[k][i]
    assert o["label"] == "solar_panel"
    o["label"] = "hotspot"; o["reason"] = hot["reason"]
S[["key", "idx", "p"]].to_csv(PROJ / "results" / f"insure_gray_{a.n}.csv", index=False)
if not a.no_refine:
    out = refine_all(out, PROJ / "data" / "9_30_test_set", mode="part", drop=0.3, ss="eo")
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in out.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"保險 {len(S)} 片（{S.key.nunique()} 張，dsup 分數 {S.p.min():.2f}–{S.p.max():.2f}）→ {a.out}：{n}")
