"""E27 分析：每片模組（以提交檔的模組框為準）取 YOLO hotspot 的最高信心（IoU ≥ 0.5 才算），比較新舊 YOLO。
  python tools/yolo_hot_compare.py --src submissions/solar_v25_topk4.json \
      --raw old=results/x06_all100/out/test_pred_fall100.json new=out/allaug/test_pred_fallaug100.json
輸出每片模組的分數表 results/yolo_hot_scores.csv（之後排序用），並印出各門檻下的數量和與 src hotspot 的重疊。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from evaluate import iou, to_poly  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--raw", nargs="+", required=True, help="名稱=路徑")
    ap.add_argument("--out", default=str(PROJ / "results" / "yolo_hot_scores.csv"))
    a = ap.parse_args()
    d = json.loads(Path(a.src).read_text(encoding="utf-8"))
    raws = {s.split("=", 1)[0]: json.loads(Path(s.split("=", 1)[1]).read_text(encoding="utf-8")) for s in a.raw}
    rows = []
    for k, objs in d.items():
        if "/IR/" not in k:
            continue
        pc = is_pseudo_color(np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB")))
        hots = {n: [(to_poly(o["points"]), o["score"]) for o in r.get(k, []) if o["label"] == "hotspot"] for n, r in raws.items()}
        for i, o in enumerate(objs):
            if o["label"] not in ("hotspot", "solar_panel"):
                continue
            p = to_poly(o["points"])
            sc = {n: max([s for h, s in hs if iou(p, h) >= 0.5] or [0.0]) for n, hs in hots.items()}
            rows.append((k, i, int(pc), int(o["label"] == "hotspot"), sc))
    names = list(raws)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("key,idx,pseudo,src_hot," + ",".join(names) + "\n")
        for k, i, pc, h, sc in rows:
            f.write(f"{k},{i},{pc},{h}," + ",".join(f"{sc[n]:.4f}" for n in names) + "\n")
    for grp, pv in (("偽彩色", 1), ("灰階", 0)):
        R = [r for r in rows if r[2] == pv]
        nh = sum(r[3] for r in R)
        print(f"== {grp}：模組 {len(R)} 片，src hotspot {nh} 片")
        for n in names:
            for c in (0.1, 0.2, 0.3, 0.5):
                sel = [r for r in R if r[4][n] >= c]
                ov = sum(r[3] for r in sel)
                print(f"  {n} conf≥{c}: {len(sel):5d} 片，其中 src 已是 hotspot {ov:4d}（{ov / max(len(sel), 1):.2f}），新增 {len(sel) - ov}")
        if len(names) >= 2:
            x = np.array([r[4][names[0]] for r in R]); y = np.array([r[4][names[1]] for r in R])
            print(f"  {names[0]} vs {names[1]} 都 ≥0.2：{int(((x >= .2) & (y >= .2)).sum())}；只有 {names[1]}：{int(((x < .2) & (y >= .2)).sum())}")


if __name__ == "__main__":
    main()

