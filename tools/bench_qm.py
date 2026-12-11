"""E31c 校準考卷：訓練 IR → 亮度分位數對應到隨機一張測試偽彩色（pack5080/aug_qm.qmap）→ 跑 v25 的偽彩色流程（整組留出），
看能不能重現 Public 已知的事實。只有重現得出來，之後才拿它選偽彩色的改動。

深度用「真實熱點數的倍數」表示（各折熱點比例不同，測試偽彩色約 6.8%）：
  種子 = 前 0.5% 模組 ≈ 0.074 倍；v25 的前 4% ≈ 0.59 倍；v26 多標的 4–6% ≈ 0.59–0.88 倍。
Public 事實：種子命中約 0.8；前 0.59 倍約 0.6；0.59–0.88 倍這段約 0.19。
同時列原始灰階（不轉換）當對照。

  python tools/bench_qm.py --folds 124 --draws 2     → reports/exp_E31_bench.md，模組表 results/bench_qm_*.pkl
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))
import hotspot_classifier as H  # noqa: E402
from aug_qm import QS, bt601, qmap  # noqa: E402
from cnn_hotspot import load_images  # noqa: E402
from module_features import FEATS, ROBUST_FEATS, module_feats  # noqa: E402
from seg_utils import is_pseudo_color  # noqa: E402
from PIL import Image  # noqa: E402

BOTH = sorted(set(FEATS + ROBUST_FEATS))
DEPTHS = [(0, 0.074), (0, 0.3), (0, 0.59), (0.59, 0.88), (0.88, 1.5)]


def test_q():
    cache = PROJ / "results" / "test_pseudo_lumq.npy"
    if cache.exists():
        return np.load(cache)
    Q = []
    for p in sorted((PROJ / "data" / "9_30_test_set" / "test" / "IR" / "image").glob("*.*")):
        rgb = np.asarray(Image.open(p).convert("RGB"))
        if is_pseudo_color(rgb):
            Q.append(np.percentile(bt601(rgb.astype(np.float32))[rgb.max(axis=2) > 8], QS))
    Q = np.array(Q, np.float32); np.save(cache, Q)
    return Q


def table(items, mode, Q, rng):
    rows = []
    for it in items:
        rgb = np.repeat(np.clip(it["gray"], 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        if mode == "qm":
            rgb = qmap(rgb, Q[rng.integers(len(Q))])
        f = module_feats(rgb, [p.tolist() for p in it["polys"]])
        for i, x in enumerate(f):
            rows.append({"fid": it["fid"], "idx": i, "y": int(it["y"][i]), **{c: x[c] for c in BOTH}})
    return pd.DataFrame(rows)


def prec_band(y, s, n_hot, lo, hi):
    o = np.argsort(-s)
    a, b = int(round(lo * n_hot)), max(int(round(hi * n_hot)), 1)
    seg = y[o[a:b]]
    return seg.mean() if len(seg) else float("nan")


def run_pipeline(df, k):
    first = pickle.load(open(PROJ / "models" / f"hotspot_clean_not{k}.pkl", "rb"))
    logit = first.decision_function(df[FEATS].values)
    hi = logit >= np.percentile(logit, 99.5)
    lo = logit <= np.percentile(logit, 70)
    s2 = H.make("lr").fit(np.vstack([df[BOTH].values[hi], df[BOTH].values[lo]]),
                          np.r_[np.ones(hi.sum()), np.zeros(lo.sum())]).decision_function(df[BOTH].values)
    return logit, s2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="124")
    ap.add_argument("--draws", type=int, default=2)
    a = ap.parse_args()
    Q = test_q()
    data = load_images()
    L = ["# E31c 校準考卷：能不能重現 Public 事實", "",
         "深度 = 真實熱點數的倍數。Public：種子（0–0.074）約 0.8、前 0.59 約 0.6、0.59–0.88 約 0.19。", "",
         "| 折 | 版本 | 熱點/模組 | 分數 | " + " | ".join(f"{lo}–{hi}" for lo, hi in DEPTHS) + " | 被漏的熱點：前 0.59 外的比例 |",
         "|---|---|---|---|" + "---|" * len(DEPTHS) + "---|"]
    for k in a.folds:
        items = [d for d in data if d["fold"] == k]
        for mode, draws in (("gray", 1), ("qm", a.draws)):
            for dr in range(draws):
                rng = np.random.default_rng(100 + dr)
                cache = PROJ / "results" / f"bench_{mode}_f{k}_d{dr}.pkl"
                df = pd.read_pickle(cache) if cache.exists() else table(items, mode, Q, rng)
                df.to_pickle(cache)
                y = df.y.values; nh = int(y.sum())
                logit, s2 = run_pipeline(df, k)
                for name, s in (("第一輪", logit), ("第二輪", s2)):
                    cells = [f"{prec_band(y, s, nh, lo, hi):.2f}" for lo, hi in DEPTHS]
                    miss = 1 - y[np.argsort(-s)[:int(round(0.59 * nh))]].sum() / max(nh, 1)
                    L.append(f"| {k} | {mode}{dr if mode == 'qm' else ''} | {nh}/{len(y)} | {name} | " + " | ".join(cells) + f" | {miss:.2f} |")
                    print(L[-1], flush=True)
    (PROJ / "reports" / "exp_E31_bench.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
