"""考卷：Public 量過命中率的各層（v25 沒選的模組，v25 索引）。和 pc_trackq.py 相同定義，另加 v80 新增 167（0.46）、v79 刪除 144（0.15）。"""
import json
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
R = PROJ / "results"


def added_hot(sub, base="solar_v25_topk4.json", want="hotspot", was="solar_panel"):
    v = json.loads((PROJ / "submissions" / base).read_text(encoding="utf-8"))
    s_ = json.loads((PROJ / "submissions" / sub).read_text(encoding="utf-8"))
    out = set()
    for k, objs in s_.items():
        pos_ = {json.dumps(o["points"]): i for i, o in enumerate(v[k])}
        for o in objs:
            if o["label"] == want:
                i = pos_.get(json.dumps(o["points"]))
                if i is not None and v[k][i]["label"] == was:
                    out.add((k, i))
    return out


def exams(extra=True):
    S = lambda f: set(map(tuple, pd.read_csv(R / f)[["key", "idx"]].values))
    E = {"thB": (S("p_thB300.csv"), 0.31), "dino": (S("p_dino300.csv"), 0.38),
         "ST100": (added_hot("solar_v46_oofst3ch.json"), 0.255), "rankadd": (added_hot("solar_v34_rankadd.json"), 0.15),
         "psat": (added_hot("solar_v44_psat3ch.json"), 0.087), "sband": (added_hot("solar_v45_sband3ch.json"), 0.087)}
    if extra:
        try:
            a80 = added_hot("solar_v80_pcadd167.json", base="solar_v69_prod600.json")
            E["v80add"] = (a80, 0.46)
        except Exception as e:  # 索引不同就略過
            print("v80add 略過", e)
    return E
