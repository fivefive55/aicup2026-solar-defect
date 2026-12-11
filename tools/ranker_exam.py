"""11/26：用 Public 量過命中率、且不是由 dsup 名次切出來的分層當「考卷」，比較各排序器（只看 v25 沒選的偽彩色模組）。
考卷：thB 0.31、dino 0.38、ST100 0.255、rankadd 0.15、psat 0.087、sband 0.087。好排序器 → 高命中層平均百分位高、低命中層低。
指標：各層平均百分位和命中率的 Spearman；高層（thB、dino、ST100）平均 − 低層（psat、sband）平均。
  python tools/ranker_exam.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJ = Path(__file__).resolve().parent.parent
R = PROJ / "results"
d = pd.read_csv(R / "v25_pc_rank.csv")[["key", "idx", "v25_hot"]]
for f, cols in [("dsup_test.csv", ["p"]), ("dsup_test_j85.csv", ["pj"]), ("dsup2_test.csv", ["p_all", "p_wide", "p_close"]),
                ("dsup_fused_test.csv", ["pf"]), ("dst_test.csv", ["dst"]), ("bag_test.csv", ["q"]), ("dst2_test.csv", ["s_st", "s_mix"]), ("dsup3_test.csv", ["p3"]), ("dsup4_test.csv", ["p4_wide", "p4_all"]), ("dgray_test.csv", ["g0", "g1", "g2"]), ("dsynth_test.csv", ["p_syn", "p_cell", "p_diode", "p_offline"]), ("strip_test.csv", ["strip_step"])]:
    d = d.merge(pd.read_csv(R / f)[["key", "idx"] + cols], on=["key", "idx"], how="left")
U = d[~d.v25_hot.astype(bool)].copy()
base = ["p", "pj", "p_all", "pf", "dst"]
for c in base + ["q", "p_wide", "p_close", "s_st", "s_mix", "p3", "p4_wide", "p4_all", "g0", "g1", "g2", "p_syn", "p_cell", "p_diode", "p_offline", "strip_step"]:
    U[c] = U[c].rank(pct=True)
U["avg_dsup3"] = U[["p", "pj", "p_all"]].mean(axis=1).rank(pct=True)
U["avg_dsup3_dst"] = U[["p", "pj", "p_all", "dst"]].mean(axis=1).rank(pct=True)
U["avg_p_dst"] = U[["p", "dst"]].mean(axis=1).rank(pct=True)
U["avg_all5"] = U[base].mean(axis=1).rank(pct=True)


def added_hot(sub):
    v = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
    s_ = json.loads((PROJ / "submissions" / sub).read_text(encoding="utf-8"))
    out = set()
    for k, objs in s_.items():
        pos_ = {json.dumps(o["points"]): i for i, o in enumerate(v[k])}
        for o in objs:
            if o["label"] == "hotspot":
                i = pos_.get(json.dumps(o["points"]))
                if i is not None and v[k][i]["label"] == "solar_panel":
                    out.add((k, i))
    return out


S = lambda f: set(map(tuple, pd.read_csv(R / f)[["key", "idx"]].values))
exams = {"thB": (S("p_thB300.csv"), 0.31), "dino": (S("p_dino300.csv"), 0.38), "ST100": (added_hot("solar_v46_oofst3ch.json"), 0.255),
         "rankadd": (added_hot("solar_v34_rankadd.json"), 0.15), "psat": (added_hot("solar_v44_psat3ch.json"), 0.087),
         "sband": (added_hot("solar_v45_sband3ch.json"), 0.087)}
keys = list(zip(U.key, U.idx))
masks = {n: np.array([t in L for t in keys]) for n, (L, _) in exams.items()}
rows = []
for c in ["p_syn", "p_cell", "p_diode", "p_offline", "strip_step", "g0", "g1", "g2", "p4_wide", "p4_all", "p3", "p", "pj", "p_all", "p_wide", "p_close", "pf", "dst", "s_st", "s_mix", "q", "avg_dsup3", "avg_p_dst", "avg_dsup3_dst", "avg_all5"]:
    mp = {n: U[c][m].mean() for n, m in masks.items()}
    rho = spearmanr([mp[n] for n in exams], [r for _, r in exams.values()]).correlation
    gap = np.mean([mp[n] for n in ("thB", "dino", "ST100")]) - np.mean([mp[n] for n in ("psat", "sband")])
    rows.append((c, round(rho, 2), round(gap, 3), *[round(mp[n], 3) for n in exams]))
T = pd.DataFrame(rows, columns=["排序器", "Spearman", "高−低", *exams]).sort_values("高−低", ascending=False)
print(T.to_string(index=False))
print("（q＝bag 融合，擬合時看過這些考卷，不公平；其餘都沒看過）")




