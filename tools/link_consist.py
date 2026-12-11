"""跨影像「同一片實體模組」標籤一致性（Fable 11/25 晚第 3 點）。用 E29 的 ORB＋單應配對（seq_smooth.build_links）。
- train：訓練 IR（GT 框、GT 標籤）。一邊是 GT 熱點時，對應的模組也是熱點的比例 vs 基準率。
- test：v25 偽彩色（v25 框）。v22 core 的對應模組裡，有多少沒被 v25 選 → results/p_link.csv（探針候選）。
  python tools/link_consist.py train
  python tools/link_consist.py test
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from seq_smooth import CFG, build_links  # noqa: E402

CFG.update(feat="sift", ncand=5)


def gray(rgb):
    return np.clip(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2], 0, 255).astype(np.uint8)


if sys.argv[1] == "train":
    from pseudo_stress import load_data
    data = load_data()
    grays = [gray(r) for _, _, r, _, _ in data]
    polys = [[np.asarray(p, np.float32) for p in P] for _, _, _, P, _ in data]
    ys = [y for *_, y in data]
    links, npairs = build_links(grays, polys)
    pos_any, pos_hit, all_n, all_hit = 0, 0, 0, 0
    for i, L in enumerate(links):
        for a, j, b in L:
            all_n += 1; all_hit += int(ys[j][b])
            if ys[i][a]:
                pos_any += 1; pos_hit += int(ys[j][b])
    print(f"影像對 {npairs}；連結 {all_n}；對應模組是熱點的基準率 {all_hit / max(all_n, 1):.3f}；"
          f"自己是熱點時對應也是熱點 {pos_hit}/{pos_any} = {pos_hit / max(pos_any, 1):.3f}")
else:
    v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
    R = pd.read_csv(PROJ / "results" / "v25_pc_rank.csv")
    keys = sorted(R.key.unique())
    grays, polys = [], []
    for k in keys:
        grays.append(gray(np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))))
        polys.append([np.asarray(o["points"], np.float32) for o in v25[k]])
    links, npairs = build_links(grays, polys)
    lab = {(k, i): o["label"] for k in keys for i, o in enumerate(v25[k])}
    core = set(zip(R.key[R.v22_hot], R.idx[R.v22_hot]))
    rows = []
    for i, L in enumerate(links):
        for a, j, b in L:
            if (keys[i], a) in core:
                rows.append((keys[j], b, lab[(keys[j], b)] == "hotspot"))
    D = pd.DataFrame(rows, columns=["key", "idx", "v25_hot"]).drop_duplicates(["key", "idx"])
    has = {keys[i] for i, L in enumerate(links) if L}
    print(f"影像對 {npairs}；有連結的影像 {len(has)}/{len(keys)}；core 對應到的模組 {len(D)}，其中 v25 已選 {int(D.v25_hot.sum())}"
          f"（{D.v25_hot.mean():.2f}，v25 整體選取率 {R.v25_hot.mean():.3f}）")
    D[~D.v25_hot][["key", "idx"]].to_csv(PROJ / "results" / "p_link.csv", index=False)
    print("沒選的 →", (~D.v25_hot).sum(), "片 results/p_link.csv")
