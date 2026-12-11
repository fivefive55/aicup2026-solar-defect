"""探測用：把提交檔裡偽彩色 IR 影像上的 hotspot 全部改回 solar_panel（其他不動）。

  python tools/variant_pseudo_off.py --src submissions/solar_v8_scene.json --out submissions/solar_v11_nopseudo.json

目的（11/20）：v8 的 376 片 hotspot 有 231 片在偽彩色影像上，訓練集沒有偽彩色、本機量不到。
比較 v11 和 v8 的 Public 分數，判斷偽彩色上的 hotspot 大多是對的還是誤報。偽彩色一律用程式判斷（seg_utils.is_pseudo_color）。
"""
import argparse
import json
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
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.loads(Path(a.src).read_text(encoding="utf-8"))
    n = 0
    for k, objs in d.items():
        if "/IR/" not in k:
            continue
        if not is_pseudo_color(np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))):
            continue
        for o in objs:
            if o["label"] == "hotspot":
                o["label"] = "solar_panel"
                o.pop("reason", None)
                n += 1
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"偽彩色上的 hotspot 改回 solar_panel：{n} 片 → {a.out}")


if __name__ == "__main__":
    main()
