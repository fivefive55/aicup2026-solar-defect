"""12/02 晚：偽彩色實體模組軌跡平滑。results/pc2_track.csv（gg_tracks2.py --tag pc2）把同一片實體模組跨影格連起來，
每個分數 c 換成 c_b = (1−w)·c + w·（同軌跡其他成員 c 的平均），w 隨其他成員數 n 增加：w = n/(n+k)。
用 ranker_exam 的考卷（Public 量過命中率的 6 層，只看 v25 沒選的模組）比較平滑前後。
  python tools/pc_trackq.py --k 2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJ = Path(__file__).resolve().parent.parent
R = PROJ / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--k", type=float, default=2.0)
ap.add_argument("--save", default="", help="存平滑後的 q 表（results/<名稱>），欄位 key, idx, q")
ap.add_argument("--save-from", default="bag_test_qmax.csv")
a = ap.parse_args()

d = pd.read_csv(R / "v25_pc_rank.csv")[["key", "idx", "v25_hot"]]
src = [("bag_test.csv", ["q"]), ("bag_test_qmax.csv", ["q"]), ("bag_test_qmin.csv", ["q"]), ("dsup_test.csv", ["p"]),
       ("dsup2_test.csv", ["p_all", "p_wide"]), ("dst_test.csv", ["dst"]), ("dsup4_test.csv", ["p4_wide"])]
names = []
for f, cols in src:
    t = pd.read_csv(R / f)[["key", "idx"] + cols]
    ren = {c: (f"{c}_{f.split('_')[-1][:-4]}" if f.startswith("bag") else c) for c in cols}
    t = t.rename(columns=ren)
    d = d.merge(t, on=["key", "idx"], how="left")
    names += list(ren.values())
T = pd.read_csv(R / "pc2_track.csv")
d = d.merge(T[["key", "idx", "track", "tlen"]], on=["key", "idx"], how="left")
d["track"] = d.track.fillna(d.key + "#" + d.idx.astype(str))
print(f"模組 {len(d)}；在 ≥2 張軌跡上 {int((d.tlen >= 2).sum())}（{(d.tlen >= 2).mean():.0%}），≥5 張 {int((d.tlen >= 5).sum())}")
# 軌跡內一致性：同軌跡成員 q 的組內相關
g = d[d.tlen >= 2].groupby("track")
for c in ("q_test", "p"):
    v = d[c]; tm = g[c].transform("mean")
    icc = 1 - ((d.loc[d.tlen >= 2, c] - tm) ** 2).mean() / d.loc[d.tlen >= 2, c].var()
    print(f"{c} 軌跡內解釋變異 {icc:.2f}")
# v25 已選的熱點：同軌跡一致嗎
vh = d[d.tlen >= 2].groupby("track").v25_hot.agg(["mean", "size"])
mix = vh[(vh["mean"] > 0) & (vh["mean"] < 1)]
print(f"v25 熱點標記：≥2 張軌跡 {len(vh)} 條，有熱點的 {int((vh['mean'] > 0).sum())}，其中混著（有的影格標有的沒標）{len(mix)}")

grp = d.groupby("track")
n_other = grp.idx.transform("size") - 1
w = n_other / (n_other + a.k)
for c in names:
    s = grp[c].transform("sum"); loo = ((s - d[c]) / n_other.replace(0, np.nan)).fillna(d[c])
    d[c + "_b"] = (1 - w) * d[c] + w * loo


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
U = d[~d.v25_hot.astype(bool)].copy()
keys = list(zip(U.key, U.idx))
masks = {n: np.array([t in L for t in keys]) for n, (L, _) in exams.items()}
print("考卷各層在 ≥2 張軌跡上的比例：", {n: round(float(U.tlen[m].ge(2).mean()), 2) for n, m in masks.items()})
rows = []
for c in names:
    for cc in (c, c + "_b"):
        r = U[cc].rank(pct=True)
        mp = {n: r[m].mean() for n, m in masks.items()}
        rho = spearmanr([mp[n] for n in exams], [x for _, x in exams.values()]).correlation
        gap = np.mean([mp[n] for n in ("thB", "dino", "ST100")]) - np.mean([mp[n] for n in ("psat", "sband")])
        rows.append((cc, round(rho, 2), round(gap, 3), *[round(mp[n], 3) for n in exams]))
print(pd.DataFrame(rows, columns=["排序器", "Spearman", "高−低", *exams]).to_string(index=False))
print("（q 系列擬合時看過這些考卷；p/p_all/p_wide/dst/p4_wide 沒看過 → 看這幾個平滑前後的差最公平）")
if a.save:
    c = "q_" + a.save_from.split("_")[-1][:-4] if a.save_from.startswith("bag") else a.save_from
    d[["key", "idx"]].assign(q=d[c + "_b"]).to_csv(R / a.save, index=False)
    print("存", a.save, "（來源", c, "）")
