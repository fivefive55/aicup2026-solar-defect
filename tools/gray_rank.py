"""11/26 F1_TEXT 保險：灰階 IR 測試影像上，用 v53 的模組框重新跑 hotspot 分類器，得到每片的機率排名。
先確認「機率 > 0.3」能重現 v53 的 158 片灰階 hotspot（證明是同一支分類器），再輸出名單給保險片用。
  python tools/gray_rank.py --model models/hotspot_lr_all.pkl
→ results/gray_rank.csv（key, idx, p, in_v53）
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from apply_hotspot import image_path, unpack  # noqa: E402
from module_features import module_feats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(PROJ / "models" / "hotspot_lr_all.pkl"))
ap.add_argument("--src", default=str(PROJ / "submissions" / "solar_v53_dsup.json"))
a = ap.parse_args()
m, feats = unpack(pickle.load(open(a.model, "rb")))
d = json.loads(Path(a.src).read_text(encoding="utf-8"))
pc = set(pd.read_csv(PROJ / "results" / "v25_pc_rank.csv").key.unique())
rows = []
for k in sorted(d):
    if "/IR/" not in k or k in pc or not d[k]:
        continue
    rgb = np.asarray(Image.open(image_path(k)).convert("RGB"))
    f = module_feats(rgb, [o["points"] for o in d[k]])
    p = m.predict_proba(np.array([[x[c] for c in feats] for x in f]))[:, 1]
    for i, (o, pr) in enumerate(zip(d[k], p)):
        rows.append((k, i, float(pr), o["label"] == "hotspot"))
R = pd.DataFrame(rows, columns=["key", "idx", "p", "in_v53"]).sort_values("p", ascending=False)
R.to_csv(PROJ / "results" / "gray_rank.csv", index=False)
hi = R.p > 0.3
print(f"模型 {Path(a.model).name}：灰階模組 {len(R)} 片；p>0.3 {hi.sum()} 片，v53 灰階 hotspot {R.in_v53.sum()} 片，兩者重疊 {(hi & R.in_v53).sum()}")
rest = R[~R.in_v53]
for n in (25, 50, 100):
    t = rest.head(n)
    print(f"  v53 沒選的前 {n} 片：p {t.p.min():.3f}–{t.p.max():.3f}，{t.key.nunique()} 張")
