"""12/02（Fable 審過的最小版）：層級比例學習。凍結 DINOv2-small 特徵（dino_sup 的同張中位相減）＋軌跡平均 → PCA →
線性 logistic。損失＝訓練域 BCE ＋ λ·各「Public 量過命中率的層」的二項對數似然（層平均預測 vs 量到的命中率）。
驗證：10 層逐一留出（留出層完全不進訓練），看留出預測和命中率的 Spearman，和 dsup p 比。
通過門檻（Fable）：Spearman ≥0.75、明顯贏 dsup、ST100 和 sband 排在 v80add、dino 之下。
  python tools/layer_learn.py [--lam 1 --pca 64]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from pc_trackq_exam import added_hot, exams  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--pca", type=int, default=64)
ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--save", default="")
a = ap.parse_args()
R = PROJ / "results"


def rel(E, img):
    E = E.copy()
    for i in np.unique(img):
        m = img == i
        E[m] -= np.median(E[m], 0)
    return E


tr = np.load(R / "dsup_train.npz"); te = np.load(R / "dsup_test.npz")
Etr = rel(tr["E"], tr["img"]); ytr = tr["y"].astype(np.float32)
Ete = rel(te["E"], te["img"])
D = pd.DataFrame({"key": te["key"], "idx": te["idx"]})
T = pd.read_csv(R / "pc2_track.csv")
D = D.merge(T[["key", "idx", "track"]], on=["key", "idx"], how="left")
D["track"] = D.track.fillna(D.key + "#" + D.idx.astype(str))
tm = pd.DataFrame(Ete).groupby(D.track.values).transform("mean").values
Xte = np.hstack([Ete, tm]).astype(np.float32)
Xtr = np.hstack([Etr, Etr]).astype(np.float32)  # 訓練沒有軌跡：用自己代替
pca = PCA(a.pca, random_state=0).fit(np.vstack([Xtr[::4], Xte]))
Ztr = pca.transform(Xtr).astype(np.float32); Zte = pca.transform(Xte).astype(np.float32)
mu, sd = Zte.mean(0), Zte.std(0) + 1e-6
Ztr = (Ztr - mu) / sd; Zte = (Zte - mu) / sd

# 層：原 7 層＋v79 刪 144（0.15）、v84 刪 95（0.22）、v86 加 152（0.35）
E = exams()
E["v79del"] = (added_hot("solar_v79_pcdrop144.json", base="solar_v69_prod600.json", want="solar_panel", was="hotspot"), 0.15)
E["v84del"] = (added_hot("solar_v84_v82drop95.json", base="solar_v82_pcboth.json", want="solar_panel", was="hotspot"), 0.22)
E["v86add"] = (added_hot("solar_v86_v84add152.json", base="solar_v84_v82drop95.json"), 0.35)
pos = {k: j for j, k in enumerate(zip(D.key, D.idx))}
LAY = {n: (np.array([pos[t] for t in L if t in pos]), h) for n, (L, h) in E.items()}
print({n: len(ix) for n, (ix, _) in LAY.items()})
dsup = pd.read_csv(R / "dsup_test.csv").merge(D[["key", "idx"]].reset_index(), on=["key", "idx"]).set_index("index").p.reindex(range(len(D))).values


def fit(layers, seed=0):
    torch.manual_seed(seed)
    w = torch.zeros(Ztr.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05, weight_decay=a.wd)
    Xt = torch.tensor(Ztr); yt = torch.tensor(ytr); Xs = torch.tensor(Zte)
    pw = torch.tensor((1 - ytr.mean()) / ytr.mean())
    for _ in range(300):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt, pos_weight=pw)
        for ix, h in layers:
            p = torch.sigmoid(Xs[ix] @ w + b).mean().clamp(1e-4, 1 - 1e-4)
            loss = loss - a.lam * (h * torch.log(p) + (1 - h) * torch.log(1 - p)) * min(len(ix), 300) / 300
        loss.backward(); opt.step()
    return torch.sigmoid(Xs @ w + b).detach().numpy()


names = list(LAY)
held = {}
for n in names:
    ho = set(LAY[n][0].tolist())
    p = fit([(np.array([j for j in LAY[m][0] if j not in ho]), LAY[m][1]) for m in names if m != n])
    r = pd.Series(p).rank(pct=True).values
    held[n] = r[LAY[n][0]].mean()
hs = [LAY[n][1] for n in names]
rd = pd.Series(dsup).rank(pct=True).values
base = {n: np.nanmean(rd[LAY[n][0]]) for n in names}
print(pd.DataFrame({"命中": hs, "留出名次": [round(held[n], 3) for n in names], "dsup名次": [round(base[n], 3) for n in names]}, index=names).to_string())
print(f"留出 Spearman {spearmanr([held[n] for n in names], hs).correlation:.2f}；dsup {spearmanr([base[n] for n in names], hs).correlation:.2f}")
print("ST100/sband 是否低於 v80add/dino：", max(held['ST100'], held['sband']) < min(held['v80add'], held['dino']))
if a.save:
    p = fit([LAY[m] for m in names])
    D.assign(q=p)[["key", "idx", "q"]].to_csv(R / a.save, index=False)
    print("存", a.save)
