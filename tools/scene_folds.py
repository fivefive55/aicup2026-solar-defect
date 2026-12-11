"""依場景分兩折（Fable 11/24：測試編號是打亂的、約一半影像有同場景的另一張，按編號前後分會漏題）。
用 seq_smooth.build_links（影像間特徵點對齊、模組對應）建影像相連圖，取連通塊，再把連通塊分到兩折（貪婪平衡張數）。
輸出 pack5080/st1/cvA.txt、cvB.txt（st1_list 的行），和 results/scene_folds.csv。
  python tools/scene_folds.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import is_pseudo_color  # noqa: E402
from seq_smooth import build_links  # noqa: E402

d = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
keys, grays, polys = [], [], []
for k in sorted(d):
    if "/IR/" not in k or not d[k]:
        continue
    rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
    if not is_pseudo_color(rgb):
        continue
    keys.append(k)
    grays.append(np.clip(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2], 0, 255).astype(np.uint8))
    polys.append([np.asarray(o["points"], np.float32) for o in d[k]])
links, _ = build_links(grays, polys)
par = list(range(len(keys)))


def find(x):
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x


for i, L in enumerate(links):
    for _, j, _ in L:
        par[find(i)] = find(j)
comp = {}
for i in range(len(keys)):
    comp.setdefault(find(i), []).append(i)
groups = sorted(comp.values(), key=len, reverse=True)
fold, size = {}, {"A": 0, "B": 0}
for g in groups:
    f = "A" if size["A"] <= size["B"] else "B"
    for i in g:
        fold[i] = f
    size[f] += len(g)
pd.DataFrame({"key": keys, "fold": [fold[i] for i in range(len(keys))],
              "comp": [find(i) for i in range(len(keys))]}).to_csv(PROJ / "results" / "scene_folds.csv", index=False)
for f in "AB":
    lines = [f"./images/IRst1/{Path(keys[i]).name.replace('test_', 'st1_')}" for i in range(len(keys)) if fold[i] == f]
    (PROJ / "pack5080" / "st1" / f"cv{f}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(keys)} 張，連通塊 {len(groups)} 個（最大 {len(groups[0])} 張、單張 {sum(len(g) == 1 for g in groups)} 個）；A {size['A']}、B {size['B']}")
