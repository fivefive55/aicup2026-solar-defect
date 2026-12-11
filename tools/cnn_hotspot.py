"""E16 IR 模組小圖 CNN（hotspot 對 正常），訓練時做偽彩色增強。目標：在壓力考卷上大幅超過 LR（E15）。

  python tools/cnn_hotspot.py --folds 1 --epochs 1      # 小測試
  python tools/cnn_hotspot.py                           # 5 折整組留出 → reports/exp_E16_cnn.md、reports/e16_oof.csv

- 以「整張影像」為單位增強，和測試時相機處理整張圖一樣：
  原圖灰階（50%）或 開發色表 inferno／plasma／magma × 亮度（不調整／每張拉滿 stretch）× JPEG（各 50%）→ BT.601 灰階。
  留出色表 hot、ironbow 只用在評分（E14 凍結考卷），從不出現在訓練。
- 每片模組切成 64×64（外接矩形加 10% 邊界、等比例縮放、補黑），兩個通道：
  ch0 = 灰階 / 255；ch1 = (灰階 − 同張圖所有模組像素的中位數) / 64（「比旁邊熱多少」）。
- 隨機水平、垂直翻轉。訓練時拿掉 E8 的可疑漏標；正樣本加權（pos_weight 10）。
- 小型 CNN（4 個卷積區塊），本機 CPU 可以跑；有 CUDA 就自動用。
"""
import argparse
import csv
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from pseudo_stress import RANGES, lut_of  # noqa: E402

TRAIN = PROJ / "data" / "9_16_train_set" / "train" / "IR"
SZ = 64
DEV = ("inferno", "plasma", "magma")
EVAL_CELLS = [("gray", None, "full", False)] + [(f"{c} {r}{' jpeg' if j else ''}", c, r, j)
                                                  for c in ("hot", "ironbow") for r in ("full", "stretch") for j in (False, True)]


def load_images():
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        folds = {r["frame_id"]: r["fold"] for r in csv.DictReader(fh)}
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    key = set(zip(sus.frame_id, sus.idx))
    data = []
    for fid in sorted(folds):
        d = json.loads((TRAIN / "label" / f"{fid}.json").read_text(encoding="utf-8"))
        sh = [s for s in d["shapes"] if len(s["points"]) >= 3]
        if not sh:
            continue
        rgb = np.asarray(Image.open(TRAIN / "image" / f"{fid}.jpg").convert("RGB"))
        gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
        data.append({"fid": fid, "fold": folds[fid], "gray": gray, "nb": rgb.max(axis=2) > 8,
                     "polys": [np.asarray(s["points"], np.float32) for s in sh],
                     "y": np.array([s["label"] == "hotspot" for s in sh], np.float32),
                     "sus": np.array([(fid, i) in key for i in range(len(sh))])})
    return data


def render(item, cm, rn, jpeg):
    """整張圖：（亮度調整 →）上色 →（JPEG →）BT.601 灰階。cm=None 表示原圖。"""
    g, nb = item["gray"], item["nb"]
    if cm is None:
        return g
    if RANGES[rn] is not None and nb.sum() > 50:
        lo, hi = np.percentile(g[nb], [2, 98])
        a, b = RANGES[rn]
        g = a + (g - lo) * (b - a) / max(hi - lo, 1.0)
    g8 = np.clip(np.round(g), 0, 255).astype(np.uint8)
    rgb = lut_of(cm)[g8]
    rgb[~nb] = 0
    if jpeg:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=85)
        rgb = np.asarray(Image.open(buf).convert("RGB")).copy()
        rgb[~nb] = 0
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def crops(gray, nb, polys):
    """每片模組 → (2, SZ, SZ)。"""
    H, W = gray.shape
    masks, vals = [], []
    for p in polys:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
        m = m.astype(bool) & nb
        masks.append(m)
        vals.append(gray[m] if m.sum() > 5 else np.zeros(1, np.float32))
    ref = float(np.median(np.concatenate(vals)))
    out = np.zeros((len(polys), 2, SZ, SZ), np.float32)
    for i, p in enumerate(polys):
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        mx, my = int((x1 - x0) * 0.1) + 1, int((y1 - y0) * 0.1) + 1
        x0, y0, x1, y1 = max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, W), min(y1 + my, H)
        c = np.where(masks[i], gray, 0.0)[y0:y1, x0:x1]
        if c.size == 0:
            continue
        h, w = c.shape
        s = SZ / max(h, w)
        c = cv2.resize(c, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        m = cv2.resize(masks[i][y0:y1, x0:x1].astype(np.uint8), (c.shape[1], c.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        oy, ox = (SZ - c.shape[0]) // 2, (SZ - c.shape[1]) // 2
        out[i, 0, oy:oy + c.shape[0], ox:ox + c.shape[1]] = c / 255.0
        out[i, 1, oy:oy + c.shape[0], ox:ox + c.shape[1]] = np.where(m, (c - ref) / 64.0, 0.0)
    return out


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(2, 24), blk(24, 48), blk(48, 96), blk(96, 128), nn.AdaptiveAvgPool2d(1))
        self.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.h(self.f(x)).squeeze(1)


def train_fold(data, k, epochs, dev, rng):
    tr = [d for d in data if d["fold"] != k]
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * ((len(tr) + 7) // 8))
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(10.0, device=dev))
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(tr))
        tot = 0.0
        for b in range(0, len(order), 8):
            xs, ys = [], []
            for i in order[b:b + 8]:
                it = tr[i]
                if rng.random() < 0.5:
                    g = it["gray"]
                else:
                    g = render(it, DEV[rng.integers(3)], ("full", "stretch")[rng.integers(2)], bool(rng.random() < 0.5))
                x = crops(g, it["nb"], it["polys"])
                keep = ~it["sus"]
                xs.append(x[keep]); ys.append(it["y"][keep])
            x = torch.from_numpy(np.concatenate(xs))
            if rng.random() < 0.5:
                x = x.flip(3)
            if rng.random() < 0.5:
                x = x.flip(2)
            y = torch.from_numpy(np.concatenate(ys))
            opt.zero_grad()
            loss = lossf(net(x.to(dev)), y.to(dev))
            loss.backward()
            opt.step(); sched.step()
            tot += float(loss)
        print(f"  折{k} epoch {ep + 1}/{epochs} loss {tot / max(1, len(order) // 8):.4f}", flush=True)
    return net


@torch.no_grad()
def predict(net, items, cm, rn, jp, dev):
    net.eval()
    out = []
    for it in items:
        x = torch.from_numpy(crops(render(it, cm, rn, jp), it["nb"], it["polys"]))
        p = torch.sigmoid(net(x.to(dev))).cpu().numpy()
        out.append(p)
    return out


def f1(y, p, thr):
    pred = p > thr
    tp = float((pred & (y > 0.5)).sum())
    P, R = tp / max(pred.sum(), 1), tp / max((y > 0.5).sum(), 1)
    return 2 * P * R / (P + R) if P + R else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="12345")
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    data = load_images()
    print(f"{len(data)} 張影像，裝置 {dev}", flush=True)
    rows = []
    for k in a.folds:
        net = train_fold(data, k, a.epochs, dev, rng)
        te = [d for d in data if d["fold"] == k]
        for name, cm, rn, jp in EVAL_CELLS:
            ps = predict(net, te, cm, rn, jp, dev)
            for it, p in zip(te, ps):
                for j, (yy, pp) in enumerate(zip(it["y"], p)):
                    rows.append((name, k, it["fid"], j, int(yy), float(pp)))
        torch.save(net.state_dict(), PROJ / "models" / f"cnn_hotspot_not{k}.pt")
    df = pd.DataFrame(rows, columns=["cell", "fold", "frame_id", "idx", "y", "p"])
    df.to_csv(PROJ / "reports" / "e16_oof.csv", index=False)
    L = ["# E16 小圖 CNN（整組留出，GT 框）", "", f"折：{a.folds}；epoch {a.epochs}", "",
         "| 評分格 | F1@0.5 | F1@0.7 | F1@0.9 |", "|---|---|---|---|"]
    for name, *_ in EVAL_CELLS:
        s = df[df.cell == name]
        L.append(f"| {name} | " + " | ".join(f"{f1(s.y.values, s.p.values, t):.3f}" for t in (0.5, 0.7, 0.9)) + " |")
    (PROJ / "reports" / "exp_E16_cnn.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
