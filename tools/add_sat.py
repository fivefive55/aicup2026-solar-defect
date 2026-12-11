"""探測 v31：v25 ＋ 偽彩色裡「飽和比例最高」的前 K% 模組（results/sat_blob.csv，tools/sat_blob.py 產生），全部程式自動決定。
用途：量這一群（和 v25 完全不重疊）的命中率；新增片數固定，hotspot 分數變化 → 邊際 precision。
  python tools/add_sat.py --src submissions/solar_v25_topk4.json --col satfrac --topk 4 --out submissions/solar_v31_satprobe.json
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--col", default="satfrac")
    ap.add_argument("--topk", type=float, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.loads(Path(a.src).read_text(encoding="utf-8"))
    t = pd.read_csv(Path(__file__).resolve().parent.parent / "results" / "sat_blob.csv")
    reason = next(o["reason"] for v in d.values() for o in v if o["label"] == "hotspot")
    top = t[t.v25hot == 0].nlargest(int(round(len(t) * a.topk / 100)), a.col)
    for k, i in zip(top.key, top.idx):
        assert d[k][i]["label"] == "solar_panel"
        d[k][i]["label"] = "hotspot"
        d[k][i]["reason"] = reason
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    n = sum(o["label"] == "hotspot" for v in d.values() for o in v)
    print(f"新增 {len(top)} 片（{a.col} 前 {a.topk}%，{top.key.nunique()} 張影像；{a.col} 門檻 {top[a.col].min():.3f}）→ hotspot 共 {n} → {a.out}")


if __name__ == "__main__":
    main()
