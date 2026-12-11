"""DINOv2 局部 patch 偏差特徵（Codex Astra 11/25 建議）：整片平均會稀釋小熱斑，
改成每個 patch 和「同張其他模組同位置 patch 的中位數」比，取偏差最大的 4 個內側 patch（去掉最外一圈）的平均 token 減參照，
連同前 4 大偏差值（1−cos）存下來，接到 dino_sup 的 LR。模組都校正成 224×112，所以同位置可以對齊（方向 180° 不定，取兩向較小者）。
  python tools/dino_loc.py train   → results/dloc_train.npz（訓練灰階 ironbow 上色，順序同 dsup_train.npz）
  python tools/dino_loc.py test    → results/dloc_test.npz（順序同 dsup_test.npz）
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from dino_sup import MEAN, STD, colorize_ironbow, crops, model  # noqa: E402

GH, GW = 8, 16  # 112/14, 224/14
INNER = np.zeros((GH, GW), bool); INNER[1:-1, 1:-1] = True
INNER = INNER.ravel()


@torch.no_grad()
def tokens(rgb, quads):
    cs = crops(rgb, quads); res = []
    for b in range(0, len(cs), 64):
        x = torch.from_numpy((cs[b:b + 64].astype(np.float32) / 255 - MEAN) / STD).permute(0, 3, 1, 2)
        res.append(torch.nn.functional.normalize(model()(pixel_values=x).last_hidden_state[:, 1:], dim=-1))
    return torch.cat(res)  # (n, 128, d)


def loc_feats(pt):
    n, P, d = pt.shape
    rot = pt.view(n, GH, GW, d).flip(1).flip(2).reshape(n, P, d)  # 轉 180°
    out = []
    for m in range(n):
        oth = [j for j in range(n) if j != m] or [m]
        ref = torch.nn.functional.normalize(pt[oth].median(0).values, dim=-1)
        refr = torch.nn.functional.normalize(rot[oth].median(0).values, dim=-1)
        d0 = 1 - (pt[m] * ref).sum(-1); d1 = 1 - (pt[m] * refr).sum(-1)
        dev, r = (d0, ref) if d0[INNER].sum() <= d1[INNER].sum() else (d1, refr)
        dv = dev.clone(); dv[~torch.from_numpy(INNER)] = -1
        top = dv.topk(4).indices
        out.append(np.r_[(pt[m, top] - r[top]).mean(0).numpy(), dv.topk(4).values.numpy()])
    return np.array(out, np.float32)


def main():
    F = []
    if sys.argv[1] == "train":
        from pseudo_stress import load_data, lut_of
        lut = lut_of("ironbow").astype(np.uint8)
        data = load_data()
        for t, (fid, k, rgb, polys, yy) in enumerate(data):
            F.append(loc_feats(tokens(colorize_ironbow(rgb, lut), polys)))
            if t % 50 == 0:
                print(f"{t}/{len(data)}", flush=True)
        np.savez(PROJ / "results" / "dloc_train.npz", F=np.concatenate(F))
    else:
        v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
        keys = sorted(pd.read_csv(PROJ / "results" / "v25_pc_rank.csv").key.unique())
        for t, k in enumerate(keys):
            rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
            F.append(loc_feats(tokens(rgb, [o["points"] for o in v25[k]])))
            if t % 20 == 0:
                print(f"{t}/{len(keys)}", flush=True)
        np.savez(PROJ / "results" / "dloc_test.npz", F=np.concatenate(F))
    print("done")


if __name__ == "__main__":
    main()
