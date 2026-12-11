"""E28 本機驗證：在「沒標籤的同一批影像」上自我訓練小 CNN（共同訓練），看能不能改善第二輪 LR 的排序。

模擬方式（灰階整組留出，唯一可靠的本機檢查）：把第 k 折當成沒標籤的測試集。
  1. 第一輪：clean LR（沒看過第 k 折）算 logit → 前 seed% 當熱點種子、後 70% 當正常。
  2. 第二輪 LR（現行做法，FEATS＋ROBUST）→ 分數 s2（基準）。
  3. CNN：只用第 k 折的種子標籤訓練（64×64 小圖，cnn_hotspot 的兩通道），影像隨機分兩半交叉預測（不預測自己訓練過的影像）→ s_cnn。
  4. 合併：兩者的排名平均。
指標：AP、P@K、F1@K（K = 真實熱點數，和測試時「取前 K%」一致）。只看有熱點的第 1、2、4 折。

  python tools/cotrain_sim.py --folds 124 --seed-top 0.5 1 2
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
import hotspot_classifier as H  # noqa: E402
from cnn_hotspot import Net, crops, load_images  # noqa: E402
from module_features import FEATS, ROBUST_FEATS  # noqa: E402

NEG_BOTTOM = 70


def rank01(s):
    return pd.Series(s).rank(pct=True).values


def train_cnn(X, y, w, dev, rng, steps=600, bs=64):
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    pos, neg = np.where((y == 1) & w)[0], np.where((y == 0) & w)[0]
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(X)
    for _ in range(steps):
        idx = np.r_[rng.choice(pos, bs // 2), rng.choice(neg, bs // 2)]
        x = Xt[idx]
        if rng.random() < 0.5:
            x = x.flip(3)
        if rng.random() < 0.5:
            x = x.flip(2)
        x = x * float(rng.uniform(0.8, 1.2))          # 小幅亮度變化
        net.train()
        opt.zero_grad()
        loss = lossf(net(x.to(dev)), torch.from_numpy(y[idx].astype(np.float32)).to(dev))
        loss.backward()
        opt.step(); sched.step()
    net.eval()
    return net


@torch.no_grad()
def predict(net, X, dev):
    out = []
    for b in range(0, len(X), 512):
        out.append(net(torch.from_numpy(X[b:b + 512]).to(dev)).cpu().numpy())
    return np.concatenate(out)


def metrics(y, s):
    k = int(y.sum())
    top = np.argsort(-s)[:k]
    p = y[top].mean()
    return average_precision_score(y, s), p   # P@K = R@K = F1@K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="124")
    ap.add_argument("--seed-top", type=float, nargs="+", default=[0.5, 1, 2])
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--nets", type=int, default=1, help="每半邊訓練幾個 CNN 取平均（降低隨機性）")
    ap.add_argument("--noise", type=float, default=0.0,
                    help="把這個比例的熱點種子換成第一輪排名 70–99%% 的隨機模組，模擬種子準確率較低的情況")
    ap.add_argument("--tag", default="", help="報告檔名後綴")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    df = pd.read_csv(PROJ / "reports" / "ir_module_features.csv", dtype={"fold": str})
    both = sorted(set(FEATS + ROBUST_FEATS))
    data = {d["fid"]: d for d in load_images()}
    print(f"裝置 {dev}", flush=True)
    L = ["# E28 同批影像自我訓練 CNN（灰階整組留出模擬）", "",
         "| 折 | 種子% | 熱點/模組 | 種子準確率 | AP 第一輪 | AP 第二輪LR | AP CNN | AP 合併 | F1@K 第二輪LR | F1@K CNN | F1@K 合併 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in a.folds:
        sub = df[df.fold == k].reset_index(drop=True)
        y = sub.y.values.astype(int)
        # 小圖（原始灰階，和第 k 折影像一致）
        X = np.zeros((len(sub), 2, 64, 64), np.float32)
        for fid, g in sub.groupby("frame_id"):
            it = data[fid]
            c = crops(it["gray"], it["nb"], it["polys"])
            X[g.index.values] = c[g.idx.values]
        first = pickle.load(open(PROJ / "models" / f"hotspot_clean_not{k}.pkl", "rb"))
        logit = first.decision_function(sub[FEATS].values)
        imgs = sub.frame_id.unique()
        rng = np.random.default_rng(0)
        half = dict(zip(imgs, rng.permutation(len(imgs)) % 2))
        hv = sub.frame_id.map(half).values
        for st in a.seed_top:
            hi = logit >= np.percentile(logit, 100 - st)
            lo = logit <= np.percentile(logit, NEG_BOTTOM)
            if a.noise > 0:
                hidx = np.where(hi)[0]
                drop = rng.choice(hidx, int(round(len(hidx) * a.noise)), replace=False)
                pool = np.where((logit > np.percentile(logit, NEG_BOTTOM)) & ~hi)[0]
                hi[drop] = False
                hi[rng.choice(pool, len(drop), replace=False)] = True
            clf = H.make("lr").fit(np.vstack([sub[both].values[hi], sub[both].values[lo]]),
                                   np.r_[np.ones(hi.sum()), np.zeros(lo.sum())])
            s2 = clf.decision_function(sub[both].values)
            lab = hi.astype(int)
            sc = np.zeros(len(sub))
            for h in (0, 1):
                tr = (hv != h) & (hi | lo)
                if ((lab == 1) & tr).sum() < 3:      # 這半邊種子太少 → 用全部種子（含自己）
                    tr = hi | lo
                for _ in range(a.nets):
                    net = train_cnn(X, lab, tr, dev, rng, steps=a.steps)
                    sc[hv == h] += predict(net, X[hv == h], dev) / a.nets
            comb = rank01(s2) + rank01(sc)
            r = [metrics(y, s) for s in (logit, s2, sc, comb)]
            L.append(f"| {k} | {st} | {y.sum()}/{len(y)} | {y[hi].mean():.2f} | {r[0][0]:.3f} | {r[1][0]:.3f} | {r[2][0]:.3f} | "
                     f"{r[3][0]:.3f} | {r[1][1]:.3f} | {r[2][1]:.3f} | {r[3][1]:.3f} |")
            print(L[-1], flush=True)
    (PROJ / "reports" / f"exp_E28_cotrain{a.tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
