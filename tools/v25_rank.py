"""重現 v25 偽彩色第二輪 LR 排名（和 self_train_test.py --topk 4 同一段程式），存成 results/v25_pc_rank.csv，
並確認前 4% 和 v25 的偽彩色 hotspot 完全一致。給尾段探針（Fable 11/25）用。
  python tools/v25_rank.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
import self_train_test as S  # noqa: E402
import pickle  # noqa: E402
from PIL import Image  # noqa: E402

d = json.loads((PROJ / "submissions" / "solar_v22_selftrain.json").read_text(encoding="utf-8"))
v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
first = pickle.load(open(PROJ / "models" / "hotspot_clean_all.pkl", "rb"))
both = sorted(set(S.FEATS + S.ROBUST_FEATS))
rows = []
for k, objs in d.items():
    if "/IR/" not in k or not objs:
        continue
    rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
    if not S.is_pseudo_color(rgb):
        continue
    f = S.module_feats(rgb, [o["points"] for o in objs])
    for i, x in enumerate(f):
        rows.append((k, i, [x[c] for c in S.FEATS], [x[c] for c in both]))
Xf = np.array([r[2] for r in rows]); Xb = np.array([r[3] for r in rows])
logit = first.decision_function(Xf)
hi = logit >= np.percentile(logit, 100 - S.SEED_TOP)
lo = logit <= np.percentile(logit, S.NEG_BOTTOM)
clf = S.H.make("lr").fit(np.vstack([Xb[hi], Xb[lo]]), np.r_[np.ones(hi.sum()), np.zeros(lo.sum())])
s2 = clf.decision_function(Xb)
D = pd.DataFrame({"key": [r[0] for r in rows], "idx": [r[1] for r in rows], "s2": s2})
D["rank"] = (-D.s2).rank(method="first").astype(int)
D["v22_hot"] = [d[k][i]["label"] == "hotspot" for k, i in zip(D.key, D.idx)]
D["v25_hot"] = [v25[k][i]["label"] == "hotspot" for k, i in zip(D.key, D.idx)]
K = int(round(len(D) * 4 / 100))
assert ((D["rank"] <= K) | D.v22_hot).eq(D.v25_hot).all(), "前 4% ∪ v22 和 v25 對不上"
D.sort_values("rank").to_csv(PROJ / "results" / "v25_pc_rank.csv", index=False)
print(f"偽彩色 {len(D)} 片，K={K}，和 v25 一致 → results/v25_pc_rank.csv")
