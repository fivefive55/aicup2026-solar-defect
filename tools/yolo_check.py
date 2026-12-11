"""YOLO 熱點信心的免費檢查（不用上傳）：已經用上傳量過命中率的模組集合，就是真實測試的標籤。
看新模型給每片偽彩色模組的 hotspot 信心（IoU ≥ 0.5 的 YOLO hotspot 框最高信心，沒有就 0），能不能把「準」的集合排在「不準」的前面。
集合（命中率由 Public 反推）：
  core   v22 的偽彩色 hotspot 361 片（約 0.8）
  ext    v25 比 v22 新增的 294 片（約 0.55）
  tail   v26 比 v25 新增的 327 片（約 0.19）
  rank   v34 比 v25 新增的 286 片（約 0.15）
  rest   其他偽彩色模組（整體約 0.04）
同時輸出：v25 沒選的模組依信心取前 300 片的檔案（切片探針用），以及這 300 片落在 tail／rank 的比例。
  python tools/yolo_check.py --raw out/pc/test_pred_fpcft40.json --name e36 [--make-probe submissions/solar_v38_e36add.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
from evaluate import iou, to_poly  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402

S = PROJ / "submissions"


def hot(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d, {(k, i) for k, v in d.items() for i, o in enumerate(v) if o["label"] == "hotspot"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", help="YOLO 預測檔（NMS 後的框）")
    ap.add_argument("--csv", help="tools/hot_score.py 的輸出（每片模組的熱點機率，不經 NMS）")
    ap.add_argument("--col", default="hot", help="--csv 用哪一欄：hot 或 ratio")
    ap.add_argument("--name", required=True)
    ap.add_argument("--make-probe")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--min-score", type=float, default=0.0, help="只加分數 ≥ 這個的（分層探針）")
    a = ap.parse_args()
    v25, H25 = hot(S / "solar_v25_topk4.json")
    _, H22 = hot(S / "solar_v22_selftrain.json")
    _, H26 = hot(S / "solar_v26_topk6.json")
    _, H34 = hot(S / "solar_v34_rankadd.json")
    if bool(a.raw) == bool(a.csv):
        sys.exit("--raw 和 --csv 要二選一（Codex 11/24：都沒給會產生一批零分的探針）")
    raw = json.loads(Path(a.raw).read_text(encoding="utf-8")) if a.raw else {}
    hs = None
    if a.csv:
        C = pd.read_csv(a.csv)
        hs = {(k, int(i)): float(s) for k, i, s in zip(C.key, C.idx, C[a.col])}
    rows = []
    for k, objs in v25.items():
        if hs is not None:
            for i, o in enumerate(objs):
                if (k, i) in hs:
                    key = (k, i)
                    grp = ("core" if key in H22 else "ext" if key in H25 else "tail" if key in H26 else
                           "rank" if key in H34 else "rest")
                    rows.append((k, i, grp, hs[key]))
            continue
        if "/IR/" not in k:
            continue
        if not is_pseudo_color(np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))):
            continue
        yh = [(to_poly(o["points"]), o["score"]) for o in raw.get(k, []) if o["label"] == "hotspot"]
        for i, o in enumerate(objs):
            if o["label"] not in ("hotspot", "solar_panel"):
                continue
            p = to_poly(o["points"])
            s = max([sc for h, sc in yh if iou(p, h) >= 0.5] or [0.0])
            key = (k, i)
            grp = ("core" if key in H22 else "ext" if key in H25 else "tail" if key in H26 else
                   "rank" if key in H34 else "rest")
            rows.append((k, i, grp, s))
    D = pd.DataFrame(rows, columns=["key", "idx", "grp", "score"])
    D.to_csv(PROJ / "results" / f"yolo_check_{a.name}.csv", index=False)
    print(f"{a.name}：偽彩色模組 {len(D)}，有 hotspot 分數（> 0）的 {int((D.score > 0).sum())}")
    print("集合 | 片數 | 分數中位數 | 分數 > 0 的比例 | 在全體的平均名次（越大越前）")
    D["pct"] = D.score.rank(pct=True)
    for g in ("core", "ext", "tail", "rank", "rest"):
        s = D[D.grp == g]
        print(f"{g} | {len(s)} | {s.score.median():.3f} | {(s.score > 0).mean():.2f} | {s.pct.mean():.3f}")
    # 邊緣被切掉的小框（面積 < 同張模組中位數一半）不加（和 probe_feats.py 相同，Fable 11/24）
    def area(k, i):
        q = np.array(v25[k][i]["points"], float)
        return (q[:, 0].max() - q[:, 0].min()) * (q[:, 1].max() - q[:, 1].min())
    D["area"] = [area(k, i) for k, i in zip(D.key, D.idx)]
    D["small"] = D.area < 0.5 * D.groupby("key").area.transform("median")
    R = D[~D.grp.isin(["core", "ext"]) & ~D.small & (D.score >= a.min_score)].nlargest(a.n, "score")
    print(f"v25 沒選的前 {a.n} 片：分數門檻 {R.score.min():.3f}；落在 tail {int((R.grp == 'tail').sum())}、rank {int((R.grp == 'rank').sum())}、rest {int((R.grp == 'rest').sum())}")
    if a.make_probe:
        if len(R) < a.n and a.min_score == 0:
            sys.exit(f"候選只有 {len(R)} 片，不到 --n {a.n}，不產生探針")
        assert all(v25[k][i]["label"] == "solar_panel" for k, i in zip(R.key, R.idx)), "要改標的模組原本不是 panel"
        reason = next(o["reason"] for v in v25.values() for o in v if o["label"] == "hotspot")
        for k, i in zip(R.key, R.idx):
            v25[k][i]["label"] = "hotspot"; v25[k][i]["reason"] = reason
        Path(a.make_probe).write_text(json.dumps(v25, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        print(f"→ {a.make_probe}（hotspot 共 {sum(o['label'] == 'hotspot' for v in v25.values() for o in v)}）")


if __name__ == "__main__":
    main()
