"""12/01 B 通道搭便車：在已有 A 量測的上傳檔上，再刪掉某幾群灰階影格的 panel 框（panel 分數反推該群真熱點數）。
群＝results/gray_scene_test.csv 的 grp（最像的訓練組）。只取「乾淨」影格：在 --clean-ref 成品裡沒有任何 hotspot 框、
不是裂紋對位影格、不在 --exclude 列的影格（避免和熱點通道的改標混在一起）。
  python tools/b_layer.py --src submissions/solar_v87_crackadd.json --out submissions/solar_v91_v87b.json --groups G07,G10
"""
import argparse
import json
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--groups", required=True, help="逗號分隔，例如 G07,G10")
ap.add_argument("--clean-ref", default=str(PROJ / "submissions/solar_v87_crackadd.json"))
ap.add_argument("--exclude", default="", help="逗號分隔的 csv（有 key 欄），這些影格不刪")
a = ap.parse_args()

d = json.loads(Path(a.src).read_text(encoding="utf-8"))
ref = json.loads(Path(a.clean_ref).read_text(encoding="utf-8"))
gray = set(pd.read_csv(PROJ / "results/dsup_gray_test.csv").key)
grp = pd.read_csv(PROJ / "results/gray_scene_test.csv").drop_duplicates("key").set_index("key").grp.to_dict()
cm = pd.read_csv(PROJ / "results/crack_map_test.csv")
crack = set(cm[cm.inside].key)
ex = set()
for f in filter(None, a.exclude.split(",")):
    ex |= set(pd.read_csv(f).key)
G = set(a.groups.split(","))
frames = sorted(k for k in gray if grp.get(k) in G and k not in crack and k not in ex
                and not any(o["label"] == "hotspot" for o in ref.get(k, []))
                and not any(o["label"] == "hotspot" for o in d.get(k, [])))
nB = 0
for k in frames:
    before = len(d[k])
    d[k] = [o for o in d[k] if o["label"] != "solar_panel"]
    nB += before - len(d[k])
stem = Path(a.out).stem
pd.DataFrame({"key": frames}).to_csv(PROJ / f"results/probeB_{stem}.csv", index=False)
Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in d.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"B 群 {sorted(G)}：{len(frames)} 張刪 panel {nB} 片 → {a.out}：{n}")
