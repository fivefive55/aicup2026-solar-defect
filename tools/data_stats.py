"""資料健檢：類別數量、reason 種類、影像尺寸、group 分布。"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent / "data"
TRAIN = ROOT / "9_16_train_set" / "train"
TEST = ROOT / "9_30_test_set" / "test"
OUT = Path(__file__).resolve().parent.parent / "reports"
OUT.mkdir(exist_ok=True)

lines = []


def p(*a):
    s = " ".join(str(x) for x in a)
    lines.append(s)
    print(s)


groups = {}
with open(ROOT / "SolarDefectDataset_supplement" / "train_groups.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        groups[row["frame_id"]] = row["group"]
gsize = Counter(groups.values())
p(f"groups: {len(gsize)} 組, 影格 {len(groups)}; 每組大小 min/median/max =",
  min(gsize.values()), sorted(gsize.values())[len(gsize) // 2], max(gsize.values()))

reasons = {"EO": Counter(), "IR": Counter()}
reason_groups = defaultdict(set)
for mod in ("EO", "IR"):
    labels = Counter()
    per_img = Counter()
    npts = Counter()
    sizes = Counter()
    img_with_anom = 0
    for lf in sorted((TRAIN / mod / "label").glob("*.json")):
        d = json.loads(lf.read_text(encoding="utf-8"))
        sizes[(d.get("imageWidth"), d.get("imageHeight"))] += 1
        shapes = d["shapes"]
        per_img[len(shapes)] += 1
        anom = False
        for s in shapes:
            labels[s["label"]] += 1
            npts[len(s["points"])] += 1
            if s["label"] != "solar_panel":
                anom = True
                r = (s.get("reason") or "").strip()
                reasons[mod][(s["label"], r)] += 1
                reason_groups[(s["label"], r)].add(groups.get(lf.stem, "?"))
        img_with_anom += anom
    p(f"\n== train {mod}")
    p("labels:", dict(labels))
    p("有異常的影像:", img_with_anom, "/", sum(per_img.values()))
    p("每張物件數 (數量:張數):", sorted(per_img.items())[:15], "...")
    p("多邊形頂點數:", sorted(npts.items())[:10])
    p("影像尺寸:", sizes.most_common(5))
    p(f"不同 reason 數: {len(reasons[mod])}")
    for (lab, r), c in reasons[mod].most_common(40):
        p(f"  {c:5d} [{lab}] groups={len(reason_groups[(lab, r)])}  {r}")

for mod in ("EO", "IR"):
    sizes = Counter(Image.open(f).size for f in sorted((TEST / mod / "image").glob("*.jpg")))
    p(f"\ntest {mod} 影像尺寸:", sizes.most_common(5))

(OUT / "data_stats.txt").write_text("\n".join(lines), encoding="utf-8")
