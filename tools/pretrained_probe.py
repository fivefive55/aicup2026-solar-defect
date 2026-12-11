"""E17 預訓練特徵 ＋ LR（線性探測）：ResNet18（ImageNet，不微調）抽每片 IR 模組的特徵，再接 LR，5 折整組留出。

  python tools/pretrained_probe.py      # → reports/exp_E17_probe.md

- 小圖沿用 E16 的切法（64×64 兩通道）→ 三通道（灰階、比同圖中位數熱多少、灰階）放大到 112，ImageNet 正規化，取 avgpool 512 維。
- 比較（都拿掉 E8 可疑漏標、class-balanced LR、門檻 0.5、GT 框）：
  hand：現行手工 FEATS；deep：512 維（先標準化、PCA 64 維）；hand+deep：兩者合併。
- 評分格：原始灰階，以及凍結考卷 hot／ironbow 的 full、stretch（有偽彩色的格子用來看偽彩色分支）。
- 依據：E16 從零訓練的 CNN 記住場景；預訓練特徵不微調、只訓練線性分類器，自由度低很多。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from cnn_hotspot import crops, load_images, render  # noqa: E402
from module_features import FEATS, module_feats  # noqa: E402

CELLS = [("gray", None, "full", False), ("hot full", "hot", "full", False), ("hot stretch", "hot", "stretch", False),
         ("ironbow full", "ironbow", "full", False), ("ironbow stretch", "ironbow", "stretch", False)]


def backbone():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    return m.eval()


@torch.no_grad()
def deep_feats(net, x2):
    x = torch.from_numpy(x2)
    x = torch.cat([x[:, :1], x[:, 1:2].clamp(-2, 2) / 4 + 0.5, x[:, :1]], 1)
    x = torch.nn.functional.interpolate(x, size=112, mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return net((x - mean) / std).numpy()


def main():
    torch.manual_seed(0)
    data = load_images()
    net = backbone()
    tables = {}
    for name, cm, rn, jp in CELLS:
        rows = []
        for it in data:
            g = render(it, cm, rn, jp)
            x2 = crops(g, it["nb"], it["polys"])
            df = deep_feats(net, x2)
            # 手工特徵在同一張渲染後的影像上算（偽彩色格子：先轉回 RGB 灰階三通道）
            rgb = np.stack([np.clip(g, 0, 255).astype(np.uint8)] * 3, axis=2)
            rgb[~it["nb"]] = 0
            hf = module_feats(rgb, [p.tolist() for p in it["polys"]])
            for j in range(len(it["polys"])):
                rows.append((it["fid"], j, it["fold"], int(it["y"][j]), bool(it["sus"][j]),
                             *[hf[j][c] for c in FEATS], *df[j]))
        cols = ["frame_id", "idx", "fold", "y", "sus", *FEATS, *[f"d{i}" for i in range(512)]]
        tables[name] = pd.DataFrame(rows, columns=cols)
        print(f"{name} 特徵完成：{len(rows)} 片", flush=True)
    dcols = [f"d{i}" for i in range(512)]

    def model(kind):
        if kind == "hand":
            return FEATS, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000))
        cols = dcols if kind == "deep" else FEATS + dcols
        return cols, lambda: make_pipeline(StandardScaler(), PCA(64, random_state=0),
                                           LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))

    def evaluate(kind, train_cell, test_cell):
        cols, mk = model(kind)
        tr_all, te_all = tables[train_cell], tables[test_cell]
        p = np.zeros(len(te_all))
        for k in "12345":
            tr = tr_all[(tr_all.fold != k) & (~tr_all.sus)]
            m = (te_all.fold == k).values
            p[m] = mk().fit(tr[cols].values, tr.y.values).predict_proba(te_all.loc[m, cols].values)[:, 1]
        y = te_all.y.values == 1
        pred = p > 0.5
        tp = (pred & y).sum()
        P, R = tp / max(pred.sum(), 1), tp / max(y.sum(), 1)
        aps = []
        from sklearn.metrics import average_precision_score
        for k in "1234":
            mm = (te_all.fold == k).values
            aps.append(average_precision_score(te_all.y.values[mm], p[mm]))
        return (2 * P * R / (P + R) if P + R else 0.0), aps

    L = ["# E17 預訓練特徵（ResNet18，不微調）＋ LR，5 折整組留出、GT 框、門檻 0.5", "",
         "訓練一律用原始灰階（偽彩色分支的訓練方式另議）；F1 是各評分格的結果，AP 是第 1–4 折（第 5 折沒有正樣本）。", "",
         "| 評分格 | hand F1 | deep F1 | hand+deep F1 | hand 各折 AP | hand+deep 各折 AP |", "|---|---|---|---|---|---|"]
    for name, *_ in CELLS:
        r = {kind: evaluate(kind, "gray", name) for kind in ("hand", "deep", "hand+deep")}
        L.append(f"| {name} | {r['hand'][0]:.3f} | {r['deep'][0]:.3f} | {r['hand+deep'][0]:.3f} | "
                 f"{'／'.join(f'{a:.2f}' for a in r['hand'][1])} | {'／'.join(f'{a:.2f}' for a in r['hand+deep'][1])} |")
        print(L[-1], flush=True)
    (PROJ / "reports" / "exp_E17_probe.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
