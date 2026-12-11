"""子串條紋特徵（11/24 修正方向）在訓練灰階 IR 上的 AUC：各熱點類型 vs 正常模組。
新特徵（沿短邊切三條）r_sband、r_nbsband、r_sblk 和舊的（沿長邊切）r_band、r_nbband 對照。
  python tools/stripe_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from hotspot_profile import group_of  # noqa: E402
from resid_feats import resid_feats  # noqa: E402

rows = []
for lp in sorted((PROJ / "data/9_16_train_set/train/IR/label").glob("*.json")):
    d = json.loads(lp.read_text(encoding="utf-8"))
    sh = [s for s in d["shapes"] if s["label"] in ("hotspot", "solar_panel") and len(s["points"]) >= 3]
    if len(sh) < 4:
        continue
    g = np.asarray(Image.open(PROJ / "data/9_16_train_set/train/IR/image" / f"{lp.stem}.jpg").convert("L"), np.float32)
    try:
        f = resid_feats(g, g > 8, [s["points"] for s in sh])
    except Exception:
        continue
    for s, x in zip(sh, f):
        rows.append({"fid": lp.stem, "type": group_of(s.get("reason", "")) if s["label"] == "hotspot" else "正常", **x})
D = pd.DataFrame(rows)
D.to_pickle(PROJ / "results" / "stripe_check.pkl")
neg = D[D.type == "正常"]
F = ["r_band", "r_nbband", "r_sband", "r_nbsband", "r_sblk", "r_siqr", "r_med", "r_nb"]
print("類型 | 片數 | " + " | ".join(F))
for t in sorted(set(D.type) - {"正常"}):
    pos = D[D.type == t]
    aucs = []
    for c in F:
        a, b = pos[c].values, neg[c].values
        r = pd.Series(np.concatenate([a, b])).rank().values
        aucs.append((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
    print(f"{t} | {len(pos)} | " + " | ".join(f"{x:.3f}" for x in aucs))
