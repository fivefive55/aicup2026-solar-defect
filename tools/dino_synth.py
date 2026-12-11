"""11/26 B1（Fable 第三輪）：合成熱斑＋凍結 DINOv2 型別分類器。外部資料只觀察，這裡的圖樣全是自己畫的。
做法：廣角訓練 IR（每張模組數 ≥40）在灰階域注入圖樣 → dsup2 的經驗色表上色（名次對應測試 Y 分位數＝自動模擬拉對比／截斷）
→ 縮到測試模組大小 → DINOv2-small 嵌入（同 dino_sup2）。
圖樣（強度單位 σ＝該張非黑像素 MAD；模組座標 60×36，切 6×10 格）：
  2 cell：1 格（六成在邊緣格），+U(2,6)σ，模糊
  3 multi：2–5 格，同上
  4 diode：沿長邊的 1/3 寬條帶，+U(0.8,2.5)σ；一半加端點小亮點
  5 diode2：2/3 寬條帶
  6 offline：整片 +U(0.8,2)σ
負例（標 0）：7 dark：模組內暗塊 −U(1,3)σ（遮蔭／髒污）；8 refl：中心在模組邊上的亮斑（一半在外，反光）
每張 Poisson(5)（至少 1）片正例＋Poisson(2) 片負例，NV=2 版。
  python tools/dino_synth.py embed   → results/dsynth_train.npz（E, y 真實標籤, syn 型別, img, fold, nmod）
  python tools/dino_synth.py fit     → (a) 只用合成訓練→真實熱點折外 AUROC（分 G02/G03/G04）
                                       (b) 只用真實訓練→各合成型別的 AUROC（盲區表）
                                       → results/dsynth_test.csv（p_syn 真實＋合成、p_cell/p_diode/p_offline）
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from dino_sup import embed, order, rel  # noqa: E402
from dino_sup2 import WIDE, colorize, test_module_area  # noqa: E402

R = PROJ / "results"
MW, MH = 60, 36
NV = 2
TYPES = {2: "cell", 3: "multi", 4: "diode", 5: "diode2", 6: "offline", 7: "dark", 8: "refl"}


def pattern(t, rng):
    """回傳模組座標（MH×MW）上的增量圖（單位 σ）。"""
    P = np.zeros((MH, MW), np.float32)
    ch, cw = MH // 6, MW // 10
    def cell_at(r, c, amp):
        P[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] += amp
    if t in (2, 3):
        n = 1 if t == 2 else rng.integers(2, 6)
        for _ in range(n):
            if rng.random() < 0.6:   # 邊緣格
                r, c = (rng.choice([0, 5]), rng.integers(0, 10)) if rng.random() < 0.5 else (rng.integers(0, 6), rng.choice([0, 9]))
            else:
                r, c = rng.integers(0, 6), rng.integers(0, 10)
            cell_at(r, c, rng.uniform(2, 6))
        P = cv2.GaussianBlur(P, (0, 0), rng.uniform(0.5, 1.0))
    elif t in (4, 5):
        k = 1 if t == 4 else 2
        start = rng.integers(0, 3 - k + 1)
        amp = rng.uniform(0.8, 2.5)
        P[start * MH // 3:(start + k) * MH // 3, :] += amp
        if rng.random() < 0.5:
            r0 = start * MH // 3 + rng.integers(0, MH // 3)
            c0 = 2 if rng.random() < 0.5 else MW - 6
            P[max(r0 - 2, 0):r0 + 2, c0:c0 + 4] += rng.uniform(2, 5)
    elif t == 6:
        P += rng.uniform(0.8, 2.0)
    elif t == 7:
        h, w = rng.integers(MH // 4, MH // 2 + 1), rng.integers(MW // 4, MW // 2 + 1)
        r, c = rng.integers(0, MH - h + 1), rng.integers(0, MW - w + 1)
        P[r:r + h, c:c + w] -= rng.uniform(1, 3)
        P = cv2.GaussianBlur(P, (0, 0), 1.5)
    return P


def inject(gray, nb, quads, picks, rng):
    """picks: list of (模組 index, 型別)。回傳新灰階。反光（8）畫在模組邊上，可跨出模組。"""
    g = gray.astype(np.float32).copy()
    sig = np.median(np.abs(g[nb] - np.median(g[nb]))) + 1.0
    H, W = g.shape
    for i, t in picks:
        q = np.array(quads[i], np.float32)
        if len(q) != 4:
            q = cv2.boxPoints(cv2.minAreaRect(q))
        q = order(q)
        if t == 8:
            e = rng.integers(0, 4); a, b = q[e], q[(e + 1) % 4]
            cx, cy = (a + b) / 2
            side = np.sqrt(abs(cv2.contourArea(q))) / 3
            yy, xx = np.mgrid[0:H, 0:W]
            blob = np.exp(-(((xx - cx) ** 2) + ((yy - cy) ** 2)) / (2 * side ** 2)).astype(np.float32)
            g += blob * rng.uniform(2, 5) * sig
            continue
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [MW, 0], [MW, MH], [0, MH]]), q)
        P = cv2.warpPerspective(pattern(t, rng), M, (W, H), flags=cv2.INTER_LINEAR)
        g += P * sig
    g = np.clip(g, 0, 255)
    g[~nb] = 0
    return g


def cmd_embed():
    from module_features import gray_of
    from pseudo_stress import load_data
    lut = np.load(R / "test_empirical_lut.npy"); Q = np.load(R / "test_pseudo_lumq.npy"); tarea = test_module_area()
    rng = np.random.default_rng(11)
    E, y, syn, img, fold, nmod = [], [], [], [], [], []
    data = [d for d in load_data() if len(d[4]) >= WIDE]
    print(f"廣角訓練影像 {len(data)} 張", flush=True)
    for t, (fid, k, rgb, polys, yy) in enumerate(data):
        normal = np.where(~yy)[0]
        for v in range(NV):
            npos = max(1, rng.poisson(5)); nneg = rng.poisson(2)
            sel = rng.choice(normal, min(len(normal), npos + nneg), replace=False)
            picks = [(i, int(rng.integers(2, 7))) for i in sel[:npos]] + [(i, int(rng.integers(7, 9))) for i in sel[npos:]]
            s = np.zeros(len(yy), int)
            for i, tt in picks:
                s[i] = tt
            g = gray_of(rgb).astype(np.float32); nb = rgb.max(axis=2) > 8
            g2 = inject(g, nb, polys, picks, rng)
            rgb2 = np.repeat(g2[..., None], 3, 2).astype(np.uint8)
            col = colorize(rgb2, polys, lut, Q[rng.integers(len(Q))], tarea)
            col = cv2.imdecode(cv2.imencode(".jpg", col[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1], cv2.IMREAD_COLOR)[..., ::-1].copy()
            E.append(embed(col, polys)); y.append(yy); syn.append(s)
            img += [t * NV + v] * len(yy); fold += [int(k)] * len(yy); nmod += [len(yy)] * len(yy)
        if t % 20 == 0:
            print(f"{t}/{len(data)}", flush=True)
    np.savez(R / "dsynth_train.npz", E=np.concatenate(E), y=np.concatenate(y), syn=np.concatenate(syn),
             img=np.array(img), fold=np.array(fold), nmod=np.array(nmod))


def cmd_fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=4000, class_weight="balanced"))
    S = np.load(R / "dsynth_train.npz")
    Xs, ys, ss, fs = rel(S["E"], S["img"]), S["y"].astype(int), S["syn"], S["fold"]
    D = np.load(R / "dsup2_train.npz")   # 真實（同樣經驗色表上色），全部影像
    Xr, yr, fr, nr, vr = rel(D["E"], D["img"]), D["y"].astype(int), D["fold"], D["nmod"], D["ver"]
    from pseudo_stress import load_data
    grp = pd.read_csv(PROJ / "data" / "SolarDefectDataset_supplement" / "train_groups.csv"); gm = dict(zip(grp.frame_id, grp.group))
    data = load_data(); gid = np.concatenate([[gm.get(d[0])] * len(d[4]) for d in data])
    gr = np.concatenate([gid, gid])[: len(yr)] if len(yr) == 2 * len(gid) else None
    # dsup2_train 的排列：每張影像 NV 版連續 → 重建 group
    gr = np.concatenate([[gm.get(d[0])] * len(d[4]) for d in data for _ in range(2)])
    synpos = (ss >= 2) & (ss <= 6) & (ys == 0)
    synneg = ((ss == 0) | (ss >= 7)) & (ys == 0)
    # (a) 只用合成訓練 → 真實熱點（dsup2_train 第 0 版）折外
    ev = vr == 0
    oof = np.full(len(yr), np.nan)
    for f in np.unique(fr):
        mtr = (fs != f) & (synpos | synneg)
        oof[(fr == f) & ev] = mk().fit(Xs[mtr], synpos[mtr].astype(int)).decision_function(Xr[(fr == f) & ev])
    res = {}
    for g in ("G02", "G03", "G04"):
        m = ev & ~np.isnan(oof) & ((gr == g) | (yr == 0))
        m &= ~((yr == 1) & (gr != g))
        res[g] = round(roc_auc_score(yr[m], oof[m]), 3)
    print(f"(a) 只用合成訓練 → 真實熱點 AUROC（熱點 vs 全部正常）：{res}；整體 AP {average_precision_score(yr[ev], oof[ev]):.3f}")
    # (b) 只用真實訓練（廣角，同 p_wide）→ 各合成型別
    wide = nr >= WIDE
    lr = mk().fit(Xr[wide], yr[wide])
    sc = lr.decision_function(Xs)
    base = sc[(ss == 0) & (ys == 0)]
    tab = {TYPES[t]: round(roc_auc_score(np.r_[np.ones((ss == t).sum()), np.zeros(len(base))], np.r_[sc[ss == t], base]), 3) for t in range(2, 9)}
    print(f"(b) 現有 wide 分類器對各合成型別 vs 正常的 AUROC（負例型 dark/refl 越低越好）：{tab}")
    # 最終：真實＋合成
    Xt_npz = np.load(R / "dsup_test.npz"); Xt = rel(Xt_npz["E"], Xt_npz["img"])
    out = pd.DataFrame({"key": Xt_npz["key"], "idx": Xt_npz["idx"]})
    Xa = np.vstack([Xr[wide], Xs[synpos | synneg]]); ya = np.r_[yr[wide], synpos[synpos | synneg].astype(int)]
    out["p_syn"] = mk().fit(Xa, ya).decision_function(Xt)
    for name, ts in (("cell", (2, 3)), ("diode", (4, 5)), ("offline", (6,))):
        pos = np.isin(ss, ts) & (ys == 0)
        m = pos | synneg
        out[f"p_{name}"] = mk().fit(Xs[m], pos[m].astype(int)).decision_function(Xt)
    # 真實＋合成的折外 AP（評真實廣角第 0 版）
    oof2 = np.full(len(yr), np.nan)
    for f in np.unique(fr):
        a1 = wide & (fr != f); a2 = (fs != f) & (synpos | synneg)
        if not ((fr == f) & ev & wide).any():
            continue
        oof2[(fr == f) & ev & wide] = mk().fit(np.vstack([Xr[a1], Xs[a2]]), np.r_[yr[a1], synpos[a2].astype(int)]).decision_function(Xr[(fr == f) & ev & wide])
    m = ~np.isnan(oof2)
    print(f"真實＋合成 折外（真實廣角）AUROC {roc_auc_score(yr[m], oof2[m]):.3f} AP {average_precision_score(yr[m], oof2[m]):.3f}（dsup2-wide 參考 AP 0.462）")
    out.to_csv(R / "dsynth_test.csv", index=False)
    print("→ results/dsynth_test.csv")


if __name__ == "__main__":
    {"embed": cmd_embed, "fit": cmd_fit}[sys.argv[1]]()
