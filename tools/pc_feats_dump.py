"""把 v25 偽彩色模組的 module_feats 全部欄位（含 E25 鄰近／去趨勢 pl_res）存成 results/pc_feats_all.csv，
並附 v25 名次（results/v25_pc_rank.csv）。給 11/25 去趨勢殘差排序（實驗室 Opus 建議）用。
  python tools/pc_feats_dump.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
import self_train_test as S  # noqa: E402

v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
R = pd.read_csv(PROJ / "results" / "v25_pc_rank.csv")
rows = []
for k in sorted(R.key.unique()):
    rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
    f = S.module_feats(rgb, [o["points"] for o in v25[k]])
    for i, x in enumerate(f):
        rows.append({"key": k, "idx": i, **{c: v for c, v in x.items() if np.isscalar(v)}})
D = pd.DataFrame(rows).merge(R, on=["key", "idx"], how="left")
D.to_csv(PROJ / "results" / "pc_feats_all.csv", index=False)
print("done", len(D), "cols", len(D.columns))
