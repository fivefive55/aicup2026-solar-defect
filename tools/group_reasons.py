"""每個 group 的影格數、異常數，以及最常見的 reason：用來推測隱藏的成因類別。"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data"
TRAIN = ROOT / "9_16_train_set" / "train"

groups = {}
with open(ROOT / "SolarDefectDataset_supplement" / "train_groups.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        groups[row["frame_id"]] = row["group"]

frames = Counter(groups.values())
stat = defaultdict(lambda: {"EO": Counter(), "IR": Counter(), "rs": defaultdict(Counter)})
for mod in ("EO", "IR"):
    for lf in (TRAIN / mod / "label").glob("*.json"):
        g = groups[lf.stem]
        for s in json.loads(lf.read_text(encoding="utf-8"))["shapes"]:
            stat[g][mod][s["label"]] += 1
            if s["label"] != "solar_panel":
                stat[g]["rs"][mod][s["reason"].strip()] += 1

for g in sorted(stat, key=lambda x: -frames[x]):
    st = stat[g]
    print(f"\n### {g}: {frames[g]} 影格  EO {dict(st['EO'])}  IR {dict(st['IR'])}")
    for mod in ("EO", "IR"):
        rs = st["rs"][mod]
        if rs:
            print(f"  {mod} 不同 reason {len(rs)} 種，例：")
            for r, c in rs.most_common(3):
                print(f"    {c:3d} {r}")
