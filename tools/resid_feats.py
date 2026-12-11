"""E33 中位數模組殘差特徵（文獻：IEC 62446-3 同排中位數參考、Teodoro 2025 模組差異、業界子串型 = 1/3 均勻微暖）。

每張影像：亮度先換成「名次百分位」（0–100，只看非黑像素）→ 不受溫度上限和整體偏亮影響。
每片模組：最小外接矩形透視校正成 24×72（長邊水平）→ 同張所有模組逐像素中位數 = 正常模組 T → 殘差 R = 模組 − T。
特徵：
  r_med     整片殘差中位數（整片變暖）
  r_band    三條（沿長邊切三段）殘差中位數的最大值 − 另外兩條平均（整條 1/3 變暖）
  r_bandmax 最熱那條的殘差中位數
  r_check   最熱那條切 6 格，各格中位數的四分位距（棋盤格）
  r_p90     殘差 p90（小亮點也有反應）
  r_nb      r_med − 最近 6 片的 r_med 中位數（和同排鄰居比）
  r_nbband  r_bandmax − 最近 6 片的 r_bandmax 中位數
用法：
  python tools/resid_feats.py --build        # 訓練全部影像的灰階版＋測試樣版（qm，抽樣同 bench_qm qm0）→ results/resid_{gray,qm}.pkl
  python tools/resid_feats.py --eval         # 灰階整組留出：FEATS vs FEATS＋殘差；考卷：補回 v25 流程漏掉的熱點
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
sys.path.insert(0, str(PROJ / "pack5080"))

RF = ["r_med", "r_band", "r_bandmax", "r_check", "r_p90", "r_nb", "r_nbband"]
SH, SW = 24, 72


def rank_img(lum, nb):
    out = np.zeros(lum.shape, np.float32)
    v = lum[nb]
    order = np.argsort(v, kind="stable")
    r = np.empty(len(v), np.float32)
    r[order] = np.arange(len(v)) / max(len(v) - 1, 1) * 100
    # 同值取平均名次，避免截頂的平台被任意排序
    vals, inv = np.unique(v, return_inverse=True)
    r = (np.bincount(inv, weights=r) / np.bincount(inv))[inv]
    out[nb] = r
    return out


def rectify(img, poly):
    rect = cv2.minAreaRect(np.asarray(poly, np.float32))
    box = cv2.boxPoints(rect).astype(np.float32)
    # 讓第一條邊是長邊
    e0 = np.linalg.norm(box[1] - box[0]); e1 = np.linalg.norm(box[2] - box[1])
    if e0 < e1:
        box = np.roll(box, -1, axis=0)
    dst = np.float32([[0, 0], [SW - 1, 0], [SW - 1, SH - 1], [0, SH - 1]])
    M = cv2.getPerspectiveTransform(box, dst)
    return cv2.warpPerspective(img, M, (SW, SH), flags=cv2.INTER_AREA), rect[0]


def resid_feats(lum, nb, polys):
    rk = rank_img(lum.astype(np.float32), nb)
    mods, cents = [], []
    for p in polys:
        m, c = rectify(rk, p)
        mods.append(m); cents.append(c)
    S = np.stack(mods)
    T = np.median(S, axis=0)
    out = []
    for R in S - T[None]:
        bands = [R[:, i * SW // 3:(i + 1) * SW // 3] for i in range(3)]
        bm = np.array([np.median(b) for b in bands])
        j = int(bm.argmax())
        cells = [np.median(c) for c in np.array_split(bands[j], 6, axis=1)]
        # 子串（旁路二極體）是順著長邊、佔寬度 1/3 的長條 → 沿短邊切三條（8×72）。上面的 bands 是沿長邊切（24×24），
        # 一整條變熱會被平均分掉（實驗室 Opus 11/24 指出，11/24 新增，舊特徵保留以便重現）。
        sb = [R[i * SH // 3:(i + 1) * SH // 3, :] for i in range(3)]
        sm = np.array([np.median(b) for b in sb])
        js = int(sm.argmax())
        # 半片電池模組：再分上下兩半，共 6 塊，取最熱的一塊
        blk = [np.median(h) for b in sb for h in np.array_split(b, 2, axis=1)]
        out.append({"r_med": float(np.median(R)), "r_band": float(bm[j] - np.delete(bm, j).mean()),
                    "r_bandmax": float(bm[j]), "r_check": float(np.subtract(*np.percentile(cells, [75, 25]))),
                    "r_p90": float(np.percentile(R, 90)),
                    "r_sband": float(sm[js] - np.delete(sm, js).mean()), "r_sbandmax": float(sm[js]),
                    "r_siqr": float(np.subtract(*np.percentile(sb[js], [75, 25]))),
                    "r_sblk": float(max(blk) - np.median(blk))})
    C = np.array(cents, np.float32)
    for i, o in enumerate(out):
        d = np.linalg.norm(C - C[i], axis=1); d[i] = np.inf
        nn = np.argsort(d)[:min(6, len(out) - 1)]
        o["r_nb"] = o["r_med"] - float(np.median([out[k]["r_med"] for k in nn])) if len(nn) else 0.0
        o["r_nbband"] = o["r_bandmax"] - float(np.median([out[k]["r_bandmax"] for k in nn])) if len(nn) else 0.0
        o["r_nbsband"] = o["r_sband"] - float(np.median([out[k]["r_sband"] for k in nn])) if len(nn) else 0.0
    return out


def build():
    from aug_qm import qmap
    from cnn_hotspot import load_images
    Q = np.load(PROJ / "results" / "test_pseudo_lumq.npy")
    data = load_images()
    for mode in ("gray", "qm"):
        rows = []
        rng = {k: np.random.default_rng(100) for k in "12345"}   # 每折各自照順序抽，和 bench_qm 的 qm0 一致
        for it in data:
            rgb = np.repeat(np.clip(it["gray"], 0, 255).astype(np.uint8)[..., None], 3, axis=2)
            if mode == "qm":
                rgb = qmap(rgb, Q[rng[it["fold"]].integers(len(Q))])
            f = resid_feats(rgb[..., 0].astype(np.float32), rgb.max(axis=2) > 8, it["polys"])
            for i, x in enumerate(f):
                rows.append({"fid": it["fid"], "idx": i, "fold": it["fold"], "y": int(it["y"][i]), **x})
        pd.DataFrame(rows).to_pickle(PROJ / "results" / f"resid_{mode}.pkl")
        print(f"{mode}: {len(rows)} 片模組", flush=True)


def evaluate():
    import pickle
    from sklearn.metrics import average_precision_score
    import hotspot_classifier as H
    from module_features import FEATS
    base = pd.read_csv(PROJ / "reports" / "ir_module_features.csv", dtype={"fold": str})
    sus = pd.read_csv(PROJ / "reports" / "e8_suspects.csv")
    susk = set(zip(sus.frame_id, sus.idx))
    g = pd.read_pickle(PROJ / "results" / "resid_gray.pkl").rename(columns={"fid": "frame_id"})
    df = base.merge(g[["frame_id", "idx"] + RF], on=["frame_id", "idx"])
    df["sus"] = [(a, b) in susk for a, b in zip(df.frame_id, df.idx)]
    L = ["# E33 中位數模組殘差特徵", "", "## 灰階整組留出 AP（訓練拿掉可疑漏標）", "",
         "| 折 | 熱點 | FEATS | FEATS＋殘差 | 只用殘差 |", "|---|---|---|---|---|"]
    for k in "124":
        tr = df[(df.fold != k) & ~df.sus]; te = df[df.fold == k]
        r = []
        for cols in (FEATS, FEATS + RF, RF):
            p = H.make("lr").fit(tr[cols].values, tr.y.values).predict_proba(te[cols].values)[:, 1]
            r.append(average_precision_score(te.y, p))
        L.append(f"| {k} | {int(te.y.sum())} | " + " | ".join(f"{x:.3f}" for x in r) + " |")
        print(L[-1], flush=True)
    # 考卷：v25 流程（bench_qm）漏掉的熱點，殘差排序器（在其他折的 qm 版本上用 GT 訓練）能補回多少
    from bench_qm import run_pipeline
    q = pd.read_pickle(PROJ / "results" / "resid_qm.pkl")
    L += ["", "## 校準考卷：v25 流程前 0.59 倍漏掉的熱點，殘差排序器在剩下的模組裡取前 0.3／0.6 倍的命中率", "",
          "| 折 | 熱點 | v25 流程抓到 | 前 0.3 倍命中 | 前 0.6 倍命中 | 隨機 |", "|---|---|---|---|---|---|"]
    for k in "124":
        bq = pd.read_pickle(PROJ / "results" / f"bench_qm_f{k}_d0.pkl")
        y = bq.y.values; nh = int(y.sum())
        _, s2 = run_pipeline(bq, k)
        sel = np.zeros(len(y), bool); sel[np.argsort(-s2)[:int(round(0.59 * nh))]] = True
        tr = q[q.fold != k]; te = q[q.fold == k].reset_index(drop=True)
        assert (te.y.values == y).all()
        sc = H.make("lr").fit(tr[RF].values, tr.y.values).decision_function(te[RF].values)
        rest = np.where(~sel)[0]
        cells = []
        for m in (0.3, 0.6):
            n = max(int(round(m * nh)), 1)
            idx = rest[np.argsort(-sc[rest])[:n]]
            cells.append(f"{int(y[idx].sum())}/{n}（{y[idx].mean():.2f}）")
        L.append(f"| {k} | {nh} | {int(y[sel].sum())} | " + " | ".join(cells) + f" | {y[rest].mean():.3f} |")
        print(L[-1], flush=True)
    (PROJ / "reports" / "exp_E33_resid.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    if a.eval:
        evaluate()
