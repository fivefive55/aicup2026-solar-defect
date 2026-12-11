"""多來源共識分層（Fable 11/24 建議）：v25 標 solar_panel 的模組，數它被幾「族」來源標成 hotspot。
各來源單獨命中率 0.15–0.2；被多個互相獨立的來源同時選中，命中率應該較高。同族（特徵相近）先合併成一票。
來源＝各探針提交檔裡「v25 是 panel、這份是 hotspot」的模組（框完全相同才算；IoU ≥ 0.5 備援）。
  python tools/consensus.py            → results/consensus.csv（key, idx, votes, fams）＋印分層數量
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
S = PROJ / "submissions"
FAMS = {  # 族 → 提交檔
    "official": ["solar_v23_basehot.json"],
    "yolo": ["solar_v16_yolohot.json", "solar_v24_selfyolo.json"],
    "lr": ["solar_v26_topk6.json", "solar_v34_rankadd.json"],
    "psat": ["solar_v32_partsat.json"],
    "stripe": ["solar_v41_sband.json", "solar_v42_sblk.json"],
    "st1": ["solar_v38_st1add.json"],
    "dark": ["solar_v35_darkspot.json", "solar_v36_dark.json"],
    "nbband": ["solar_v37_nbband.json"],
}


def box(o):
    q = np.array(o["points"], float)
    return q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    it = iw * ih
    return it / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - it + 1e-9)


v25 = json.loads((S / "solar_v25_topk4.json").read_text(encoding="utf-8"))
votes = {}
for fam, files in FAMS.items():
    sel = set()
    for f in files:
        d = json.loads((S / f).read_text(encoding="utf-8"))
        nf = 0
        for k, objs in v25.items():
            hot = [o for o in d.get(k, []) if o["label"] == "hotspot"]
            if not hot:
                continue
            exact = {json.dumps(o["points"]) for o in hot}
            hb = [box(o) for o in hot]
            for i, o in enumerate(objs):
                if o["label"] != "solar_panel":
                    continue
                if json.dumps(o["points"]) in exact or any(iou(box(o), b) >= 0.5 for b in hb):
                    sel.add((k, i)); nf += 1
        print(f"  {fam:8s} {f}: {nf}")
    for m in sel:
        votes.setdefault(m, []).append(fam)
D = pd.DataFrame([(k, i, len(v), "+".join(v)) for (k, i), v in votes.items()], columns=["key", "idx", "votes", "fams"])
D = D.sort_values(["votes", "key", "idx"], ascending=[False, True, True])
D.to_csv(PROJ / "results" / "consensus.csv", index=False)
print("v25 沒選、被 ≥n 族選中：", {n: int((D.votes >= n).sum()) for n in range(1, 6)})
print(D[D.votes >= 3].fams.value_counts().head(12).to_string())
