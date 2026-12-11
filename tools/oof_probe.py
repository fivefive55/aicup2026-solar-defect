"""場景分折自我訓練的折外分數合併 → 三通道探針（Fable 11/24：兩折模型把握度不同，不能用原始機率合併）。
每個模型族 X 有 XA（只用 A 折偽標籤訓練 → 打 B 折）和 XB（→ 打 A 折）。
各折內先轉百分位名次，再把各族名次平均；v25 標 panel、不是邊緣小框的模組照平均名次排序：
  前 --top 片改標 hotspot（A 組）；接下來 --bdel 片只刪 panel 框（B 組）；--crack-dup 把 v25 每個 crack 框各複製一份（crack 通道）。
  python tools/oof_probe.py --fams cvg,cvn --top 100 --bdel 200 --crack-dup --out submissions/solar_v46_oofst3ch.json
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
R = PROJ / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--fams", default="cvg,cvn")
ap.add_argument("--top", type=int, default=100)
ap.add_argument("--bdel", type=int, default=200)
ap.add_argument("--crack-dup", action="store_true")
ap.add_argument("--out")
a = ap.parse_args()

F = pd.read_csv(R / "scene_folds.csv")[["key", "fold"]]
v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
parts = []
for fam in a.fams.split(","):
    ss = []
    for m, other in (("A", "B"), ("B", "A")):  # XA 打 B 折、XB 打 A 折
        S = pd.read_csv(R / f"hot_score_{fam}{m}.csv")[["key", "idx", "hot"]].merge(F, on="key")
        S = S[S.fold == other].copy()
        S[fam] = S.hot.rank(pct=True)
        ss.append(S[["key", "idx", "fold", fam]])
    parts.append(pd.concat(ss))
D = parts[0]
for p in parts[1:]:
    D = D.merge(p.drop(columns="fold"), on=["key", "idx"])
fams = a.fams.split(",")
D["score"] = D[fams].mean(axis=1)


def area(k, i):
    q = np.array(v25[k][i]["points"], float)
    return (q[:, 0].max() - q[:, 0].min()) * (q[:, 1].max() - q[:, 1].min())


D["label"] = [v25[k][i]["label"] for k, i in zip(D.key, D.idx)]
D["area"] = [area(k, i) for k, i in zip(D.key, D.idx)]
D["small"] = D.area < 0.5 * D.groupby("key").area.transform("median")
G = pd.read_csv(R / "yolo_check_st1g.csv")[["key", "idx", "grp"]]
D = D.merge(G, on=["key", "idx"], how="left")
print("各族名次的組平均（全 200 張折外）：")
print(D.groupby("grp")[fams + ["score"]].mean().round(3).loc[["core", "ext", "tail", "rank", "rest"]].to_string())
if len(fams) > 1:
    print("族間 Spearman（v25 沒選的）：", D[D.label == "solar_panel"][fams].corr(method="spearman").round(3).values.tolist())
C = D[(D.label == "solar_panel") & ~D.small].sort_values("score", ascending=False)
A, B = C.iloc[:a.top], C.iloc[a.top:a.top + a.bdel]
for nm, X in (("A 組", A), ("B 組", B)):
    print(f"{nm} {len(X)} 片：A/B 折 {dict(X.fold.value_counts())}、{dict(X.grp.value_counts())}、名次 {X.score.min():.4f}–{X.score.max():.4f}")
if a.out:
    out = copy.deepcopy(v25)
    reason = next(o["reason"] for v in v25.values() for o in v if o["label"] == "hotspot")
    for k, i in zip(A.key, A.idx):
        out[k][i]["label"] = "hotspot"; out[k][i]["reason"] = reason
    drop = {}
    for k, i in zip(B.key, B.idx):
        drop.setdefault(k, set()).add(int(i))
    for k, s in drop.items():
        out[k] = [o for j, o in enumerate(out[k]) if j not in s]
    nd = 0
    if a.crack_dup:
        for k in out:
            out[k] = out[k] + [copy.deepcopy(o) for o in out[k] if o["label"] == "crack"]
        nd = sum(o["label"] == "crack" for v in v25.values() for o in v)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    stem = Path(a.out).stem
    A[["key", "idx", "score", "grp"]].to_csv(R / f"{stem}_A.csv", index=False)
    B[["key", "idx", "score", "grp"]].to_csv(R / f"{stem}_B.csv", index=False)
    n = {c: sum(o["label"] == c for v in out.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
    print(f"→ {a.out}：A {len(A)}、刪框 {len(B)}、crack 複製 {nd}；{n}")
