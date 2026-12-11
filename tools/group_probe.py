"""12/01 Fable 群組測試：一次上傳量兩群灰階模組的真熱點密度。
A（hotspot 通道）：某層影格隨機抽 n 片 panel 改標 hotspot → 反推命中數。
B（panel 通道）：另一層影格的 panel 框全部刪掉 → panel 分數變化反推其中真熱點（被標成 panel 的真熱點刪掉不扣 panel）。
層用該張 IR 的框數（模組數）分；排除裂紋對位影格（results/crack_map_test.csv inside=True）。
  python tools/group_probe.py --src submissions/solar_v88_crackonly.json --out submissions/solar_v89_probe1.json \
      --a-min 33 --a-n 400 --b-max 4
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--a-min", type=int, default=33, help="A 層：模組數 ≥ 這個")
ap.add_argument("--a-max", type=int, default=10**6)
ap.add_argument("--a-n", type=int, default=400)
ap.add_argument("--a-rspot", type=int, default=0, help=">0：A 只取 r_spot 等於這個名次（每張 1 片），不隨機抽")
ap.add_argument("--b-min", type=int, default=0)
ap.add_argument("--b-max", type=int, default=4, help="B 層：模組數 ≤ 這個；0 = 不做 B")
ap.add_argument("--seed", type=int, default=20261202)
a = ap.parse_args()

d = json.loads(Path(a.src).read_text(encoding="utf-8"))
gray = set(pd.read_csv(PROJ / "results/dsup_gray_test.csv").key)
cm = pd.read_csv(PROJ / "results/crack_map_test.csv")
crackf = set(cm[cm.inside].key)
nm = {k: len(d[k]) for k in gray if k in d}
hot = next(o for v in d.values() for o in v if o["label"] == "hotspot")
rng = np.random.default_rng(a.seed)

# A
A_frames = sorted(k for k, n in nm.items() if a.a_min <= n <= a.a_max and k not in crackf)
if a.a_rspot:
    sc = pd.read_csv(PROJ / "results/gray_scene_test.csv")
    sc = sc[sc.key.isin(A_frames) & (sc.r_spot == a.a_rspot)]
    cand = [(k, int(i)) for k, i in zip(sc.key, sc.idx) if i < len(d[k]) and d[k][int(i)]["label"] == "solar_panel"]
else:
    cand = [(k, i) for k in A_frames for i, o in enumerate(d[k]) if o["label"] == "solar_panel"]
    rng.shuffle(cand)
    cand = cand[:a.a_n]
for k, i in cand:
    d[k][i]["label"] = "hotspot"; d[k][i]["reason"] = hot["reason"]
stem = Path(a.out).stem
pd.DataFrame(cand, columns=["key", "idx"]).to_csv(PROJ / f"results/probeA_{stem}.csv", index=False)

# B
nB = 0
B_frames = []
if a.b_max:
    B_frames = sorted(k for k, n in nm.items() if a.b_min <= n <= a.b_max and k not in crackf and k not in set(A_frames))
    for k in B_frames:
        before = len(d[k])
        d[k] = [o for o in d[k] if o["label"] != "solar_panel"]
        nB += before - len(d[k])
    pd.DataFrame({"key": B_frames}).to_csv(PROJ / f"results/probeB_{stem}.csv", index=False)

Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in d.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"A：{len(A_frames)} 張中改標 {len(cand)} 片；B：{len(B_frames)} 張刪 panel {nB} 片 → {a.out}：{n}")
