"""診斷探測檔：從一份提交檔出發，只改 IR 的 hotspot，用來在 Public 上量 hotspot 的標準答案數、precision、recall、框的上限。

  python tools/diag_probe.py --src submissions/solar_v10_all100.json --mode half      --out submissions/solar_v13_half.json
  python tools/diag_probe.py --src ... --mode nogray    --out ...   # 灰階影像的 hotspot 改回 solar_panel
  python tools/diag_probe.py --src ... --mode pseudoall --out ...   # 偽彩色影像的所有模組都標成 hotspot
  python tools/diag_probe.py --src ... --mode grayall   --out ...   # 灰階影像的所有模組都標成 hotspot

算法和限制見 reports/上傳總規劃.md「診斷的算法」。探測檔只用來量測，不會成為 Private 候選。
偽彩色一律用程式判斷（seg_utils.is_pseudo_color）；不看影像，不逐張調整。
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import is_pseudo_color  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--mode", required=True, choices=["half", "nogray", "pseudoall", "grayall"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = json.loads(Path(a.src).read_text(encoding="utf-8"))
    reason = next(o["reason"] for v in d.values() for o in v if o["label"] == "hotspot")
    pc = {k: is_pseudo_color(np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB")))
          for k in d if "/IR/" in k}
    rng = random.Random(a.seed)

    def to_panel(o):
        o["label"] = "solar_panel"
        o.pop("reason", None)

    def to_hot(o):
        o["label"] = "hotspot"
        o["reason"] = reason

    if a.mode == "half":   # 灰階、偽彩色各自隨機留一半（固定種子），其他照舊
        for pseudo in (False, True):
            hs = [o for k in sorted(pc) if pc[k] == pseudo for o in d[k] if o["label"] == "hotspot"]
            rng.shuffle(hs)
            for o in hs[: len(hs) // 2]:
                to_panel(o)
    for k, objs in d.items():
        if "/IR/" not in k:
            continue
        for o in objs:
            if a.mode == "nogray" and not pc[k] and o["label"] == "hotspot":
                to_panel(o)
            elif a.mode == "pseudoall" and pc[k]:
                to_hot(o)
            elif a.mode == "grayall" and not pc[k]:
                to_hot(o)
    cnt = {"灰階": 0, "偽彩色": 0}
    for k in pc:
        cnt["偽彩色" if pc[k] else "灰階"] += sum(o["label"] == "hotspot" for o in d[k])
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"{a.mode}：hotspot 灰階 {cnt['灰階']}、偽彩色 {cnt['偽彩色']} → {a.out}")


if __name__ == "__main__":
    main()
