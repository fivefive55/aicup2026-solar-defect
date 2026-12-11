"""E31b：第 4 折留出 IR 的 hotspot 分數——灰階原版（val_pred_f4，原 IR）vs 測試樣訓練（val_pred_f4qm，測試樣 IR）。
只評 IR；各信心門檻下的 hotspot／panel TIoU-F1。
  python tools/f4qm_eval.py
"""
import csv
import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from evaluate import evaluate, load_gt  # noqa: E402

fids = sorted({l.split("/")[-1][:-4] for l in (PROJ / "data/yolo_seg/fold4_val.txt").read_text(encoding="utf-8").split()})
groups = {r["frame_id"]: r["group"] for r in csv.DictReader(open(PROJ / "data/SolarDefectDataset_supplement/train_groups.csv", encoding="utf-8"))} \
    if (PROJ / "data/SolarDefectDataset_supplement/train_groups.csv").exists() else {}
gt = {k: v for k, v in load_gt(PROJ / "data/9_16_train_set", fids, groups).items() if "/IR/" in k}


def load(p):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    return {k.replace("/IRqm/", "/IR/"): v for k, v in d.items() if "/IR" in k}


print("GT hotspot", sum(x[0] == "hotspot" for v in gt.values() for x in v), "IR 影像", len(gt))
for p in (PROJ / "results/5080_pack2/out/val_pred_f4.json", PROJ / "out/f4qm/val_pred_f4qm.json"):
    d = load(p)
    print(p.name, "張", len(d), "hotspot 框", sum(o["label"] == "hotspot" for v in d.values() for o in v))
for name, p in [("灰階原版 f4", PROJ / "results/5080_pack2/out/val_pred_f4.json"), ("測試樣 f4qm", PROJ / "out/f4qm/val_pred_f4qm.json")]:
    d = load(p)
    for th in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
        pr = {k: [o for o in v if o["score"] >= th] for k, v in d.items()}
        r = evaluate(pr, gt)
        print(f"{name} th={th}: hotspot {r['TIoU_hotspot']:.3f} panel {r['TIoU_solar_panel']:.3f}")
