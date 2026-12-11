"""5 折整組留出（統整.md「驗證設計」）：同一個 group 不拆，G04 自成一折。

輸出 data/folds.csv（frame_id, group, fold），同編號的 EO、IR 自然在同一折。
"""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "data"
FOLDS = {
    1: ("G04",),
    2: ("G02",),
    3: ("G01", "G05"),
    4: ("G03", "G10", "G09", "G06"),
    5: ("G07", "G11", "G12", "G08"),
}
EXPECTED = {1: 305, 2: 197, 3: 299, 4: 117, 5: 128}

g2f = {g: f for f, gs in FOLDS.items() for g in gs}
rows = []
with open(ROOT / "SolarDefectDataset_supplement" / "train_groups.csv", encoding="utf-8-sig") as fh:
    for r in csv.DictReader(fh):
        rows.append((r["frame_id"], r["group"], g2f[r["group"]]))   # 沒列到的 group 會在這裡報錯

cnt = Counter(f for _, _, f in rows)
assert dict(cnt) == EXPECTED, f"折的筆數不對：{dict(cnt)}"
assert len(rows) == 1046

with open(ROOT / "folds.csv", "w", encoding="utf-8", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame_id", "group", "fold"])
    w.writerows(sorted(rows))
print("data/folds.csv 寫好了：", dict(sorted(cnt.items())))
