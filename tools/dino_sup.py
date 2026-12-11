"""DINOv2 有監督熱點分類（11/25）：訓練灰階 IR → 每張拉滿（p2→0、p98→255）→ ironbow 上色（模擬測試偽彩色，E14／palette_check）
→ 模組透視校正 224×112 → DINOv2-small 的 CLS＋patch 平均（768 維）→ 減掉同張影像的中位數（只留「跟同張其他片的差別」）
→ LR（標準化、L2）。用 data/folds.csv 的 5 折算折外 AUROC；再用全部訓練資料套到測試偽彩色模組（框用 v25）。
預訓練模型 facebook/dinov2-small（規則允許，報告揭露）。
  python tools/dino_sup.py embed-train   → results/dsup_train.npz（快取）
  python tools/dino_sup.py embed-test    → results/dsup_test.npz
  python tools/dino_sup.py fit           → 折外 AUROC、results/dsup_test.csv（key, idx, p）
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
W, H = 224, 112
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
_model = None
# 11/25 變體（環境變數）：DSUP_MODEL＝facebook/dinov2-base 等；DSUP_PAL＝inferno（訓練上色用的色表）；DSUP_TAG＝輸出檔名後綴
MODEL = os.environ.get("DSUP_MODEL", "facebook/dinov2-small")
PAL = os.environ.get("DSUP_PAL", "ironbow")
TAG = os.environ.get("DSUP_TAG", "")


def model():
    global _model
    if _model is None:
        torch.set_num_threads(max(1, os.cpu_count() - 2))
        from transformers import AutoModel
        _model = AutoModel.from_pretrained(MODEL).eval()
    return _model


def order(q):
    c = q.mean(0); ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]); q = q[np.argsort(ang)]
    i = np.argmin(q.sum(1)); q = np.roll(q, -i, 0)
    if np.linalg.norm(q[1] - q[0]) < np.linalg.norm(q[2] - q[1]):
        q = np.roll(q, -1, 0)
    return q.astype(np.float32)


def crops(rgb, quads):
    out = []
    for q in quads:
        q = np.array(q, np.float32)
        if len(q) != 4:
            q = cv2.boxPoints(cv2.minAreaRect(q))
        M = cv2.getPerspectiveTransform(order(q), np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
        out.append(cv2.warpPerspective(rgb, M, (W, H), flags=cv2.INTER_LINEAR))
    return np.stack(out)


@torch.no_grad()
def embed(rgb, quads):
    cs = crops(rgb, quads); res = []
    for b in range(0, len(cs), 64):
        x = torch.from_numpy((cs[b:b + 64].astype(np.float32) / 255 - MEAN) / STD).permute(0, 3, 1, 2)
        hs = model()(pixel_values=x).last_hidden_state
        res.append(torch.cat([hs[:, 0], hs[:, 1:].mean(1)], 1).numpy())
    return np.concatenate(res)


def colorize_ironbow(rgb, lut):
    from module_features import gray_of
    g = gray_of(rgb); nb = rgb.max(axis=2) > 8
    if nb.sum() > 50:
        lo, hi = np.percentile(g[nb], [2, 98])
        g = (g - lo) * 255.0 / max(hi - lo, 1.0)
    out = lut[np.clip(np.round(g), 0, 255).astype(np.uint8)].astype(np.uint8)
    out[~nb] = 0
    return out


def rel(E, img_ids):
    """每片減同張影像的中位數。"""
    E = E.copy()
    for u in np.unique(img_ids):
        m = img_ids == u
        E[m] -= np.median(E[m], 0)
    return E


def main():
    cmd = sys.argv[1]
    if cmd == "embed-train":
        from pseudo_stress import load_data, lut_of
        lut = lut_of(PAL).astype(np.uint8)
        E, y, img, fold = [], [], [], []
        data = load_data()
        jq = int(sys.argv[2]) if len(sys.argv) > 2 else 0   # >0：上色後 JPEG 重壓（Fable 穩健化檢查）
        for t, (fid, k, rgb, polys, yy) in enumerate(data):
            c = colorize_ironbow(rgb, lut)
            if jq:
                c = cv2.imdecode(cv2.imencode(".jpg", c[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, jq])[1], cv2.IMREAD_COLOR)[..., ::-1].copy()
            E.append(embed(c, polys)); y.append(yy); img += [t] * len(yy); fold += [int(k)] * len(yy)
            if t % 50 == 0:
                print(f"{t}/{len(data)}", flush=True)
        np.savez(PROJ / "results" / (f"dsup_train{TAG}_j{jq}.npz" if jq else f"dsup_train{TAG}.npz"), E=np.concatenate(E), y=np.concatenate(y), img=np.array(img), fold=np.array(fold))
    elif cmd == "embed-test":
        v25 = json.loads((PROJ / "submissions" / "solar_v25_topk4.json").read_text(encoding="utf-8"))
        keys = sorted(pd.read_csv(PROJ / "results" / "v25_pc_rank.csv").key.unique())
        E, img, kk, ii = [], [], [], []
        for t, k in enumerate(keys):
            rgb = np.asarray(Image.open(PROJ / "data" / "9_30_test_set" / k).convert("RGB"))
            e = embed(rgb, [o["points"] for o in v25[k]])
            E.append(e); img += [t] * len(e); kk += [k] * len(e); ii += list(range(len(e)))
            if t % 20 == 0:
                print(f"{t}/{len(keys)}", flush=True)
        np.savez(PROJ / "results" / f"dsup_test{TAG}.npz", E=np.concatenate(E), img=np.array(img), key=np.array(kk), idx=np.array(ii))
    elif cmd == "fit":
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score, average_precision_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        tr = np.load(PROJ / "results" / "dsup_train.npz")
        X, y, fold = rel(tr["E"], tr["img"]), tr["y"].astype(int), tr["fold"]
        mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=3000, class_weight="balanced"))
        oof = np.zeros(len(y))
        for f in np.unique(fold):
            m = fold == f
            oof[m] = mk().fit(X[~m], y[~m]).decision_function(X[m])
        print(f"折外 AUROC {roc_auc_score(y, oof):.3f}  AP {average_precision_score(y, oof):.3f}  正例 {y.sum()}/{len(y)}")
        for f in np.unique(fold):
            m = fold == f
            if y[m].any():
                print(f"  折 {f}: AUROC {roc_auc_score(y[m], oof[m]):.3f}")
        te = np.load(PROJ / "results" / "dsup_test.npz")
        p = mk().fit(X, y).decision_function(rel(te["E"], te["img"]))
        pd.DataFrame({"key": te["key"], "idx": te["idx"], "p": p}).to_csv(PROJ / "results" / "dsup_test.csv", index=False)
        print("→ results/dsup_test.csv")


if __name__ == "__main__":
    main()
