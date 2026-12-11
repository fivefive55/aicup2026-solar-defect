"""把 YOLO 自己的 hotspot 預測加進提交檔：模組框和 YOLO hotspot 框 IoU ≥ 0.5、而且 YOLO 信心 ≥ --conf，就標成 hotspot。

  python tools/add_yolo_hot.py --src submissions/solar_v10_all100.json \
      --raw results/x06_all100/out/test_pred_fall100.json --where pseudo --conf 0.2 --out submissions/solar_v16_yolohot.json

依據（11/21 診斷）：v14／v15 算出偽彩色分支 P 0.85、R 0.16 → 很準但抓太少；分類器的機率幾乎只有 0 和 1，降門檻只多 140 片。
全資料 YOLO 在偽彩色影像上判出的 hotspot（信心 ≥ 0.2）有 191 片，其中只有 19 片和分類器重疊 → 是另一批候選。
只改偽彩色（--where pseudo）；灰階本機驗證不了（各折 YOLO 沒看過留出的場景），先不動。偽彩色一律用程式判斷。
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
    ap.add_argument("--raw", required=True)
    ap.add_argument("--where", choices=["pseudo", "gray", "all"], default="pseudo")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.loads(Path(a.src).read_text(encoding="utf-8"))
    raw = json.loads(Path(a.raw).read_text(encoding="utf-8"))
    reason = next(o["reason"] for v in d.values() for o in v if o["label"] == "hotspot")
    added = 0
    for k, objs in d.items():
        if "/IR/" not in k:
            continue
        pc = is_pseudo_color(np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB")))
        if (a.where == "pseudo" and not pc) or (a.where == "gray" and pc):
            continue
        yh = [to_poly(o["points"]) for o in raw.get(k, []) if o["label"] == "hotspot" and o["score"] >= a.conf]
        if not yh:
            continue
        for o in objs:
            if o["label"] != "hotspot" and any(iou(to_poly(o["points"]), h) >= 0.5 for h in yh):
                o["label"] = "hotspot"
                o["reason"] = reason
                added += 1
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"新增 hotspot {added} 片（{a.where}，YOLO 信心 ≥ {a.conf}）→ {a.out}")


if __name__ == "__main__":
    main()
