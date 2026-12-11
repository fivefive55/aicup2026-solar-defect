"""11/26 觀察外部資料 Raptor Maps InfraredSolarModules（MIT；只觀察、不訓練）：
- 每類隨機 48 張拼成總覽圖 → reports/raptor_look/<類別>.png（放大 4 倍、最近鄰）
- 每張自動統計：熱區（> 模組中位數＋k×MAD）面積比例、熱區外接框長寬比、熱區重心位置、峰值對比、熱區連通塊數
- 同樣統計套到我們訓練 IR 的 hotspot 與正常模組（透視校正到 40×24），分 G02／G03／G04 → 對照
  python tools/raptor_look.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "ext" / "raptor" / "raw"
OUT = PROJ / "reports" / "raptor_look"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJ / "tools"))


def find_meta():
    return next(RAW.rglob("module_metadata.json"))


def stats(g):
    """g：單通道模組影像（float，長邊在 x）。回傳熱區統計。"""
    g = g.astype(np.float32)
    med = np.median(g); mad = np.median(np.abs(g - med)) + 1.0
    hot = g > med + 3 * mad
    n, lab, st, cen = cv2.connectedComponentsWithStats(hot.astype(np.uint8), connectivity=8)
    area = hot.mean()
    if n > 1:
        big = 1 + np.argmax(st[1:, 4])
        x, y, w, h, a = st[big]
        cx, cy = cen[big][0] / g.shape[1], cen[big][1] / g.shape[0]
        ar = max(w, h) / max(min(w, h), 1)
        bigfrac = a / g.size
    else:
        cx = cy = ar = bigfrac = np.nan
    return dict(hot_area=area, n_blobs=n - 1, big_frac=bigfrac, big_ar=ar, cx=cx, cy=cy,
                peak_z=(g.max() - med) / mad, p99_med=float(np.percentile(g, 99) - med))


def load_raptor():
    meta = json.loads(find_meta().read_text(encoding="utf-8"))
    base = find_meta().parent
    rows, imgs = [], {}
    for k, v in meta.items():
        p = base / v["image_filepath"]
        a = np.asarray(Image.open(p).convert("L"))
        if a.shape[0] > a.shape[1]:
            a = a.T          # 長邊放 x
        s = stats(a); s["cls"] = v["anomaly_class"]; s["id"] = k
        rows.append(s); imgs[k] = a
    return pd.DataFrame(rows), imgs


def montage(arrs, ncol=8, scale=4):
    h, w = arrs[0].shape
    rows = []
    for r in range(0, len(arrs), ncol):
        row = [np.pad(cv2.resize(a, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST), 2, constant_values=255) for a in arrs[r:r + ncol]]
        while len(row) < ncol:
            row.append(np.full_like(row[0], 255))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def train_modules():
    """訓練 IR：hotspot 全部＋各組正常模組抽樣，透視校正成 40×24。"""
    from dino_sup import order
    grp = pd.read_csv(PROJ / "data" / "SolarDefectDataset_supplement" / "train_groups.csv")
    gmap = dict(zip(grp.frame_id, grp.group))
    rng = np.random.default_rng(0)
    rows, imgs = [], {}
    for f in sorted((PROJ / "data" / "9_16_train_set" / "train" / "IR" / "label").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        img = np.asarray(Image.open(PROJ / "data" / "9_16_train_set" / "train" / "IR" / "image" / (f.stem + ".jpg")).convert("L"))
        for i, s in enumerate(d["shapes"]):
            if len(s["points"]) < 3:
                continue
            hot = s["label"] == "hotspot"
            if not hot and rng.random() > 0.03:
                continue
            q = np.array(s["points"], np.float32)
            if len(q) != 4:
                q = cv2.boxPoints(cv2.minAreaRect(q))
            M = cv2.getPerspectiveTransform(order(q), np.float32([[0, 0], [40, 0], [40, 24], [0, 24]]))
            a = cv2.warpPerspective(img, M, (40, 24), flags=cv2.INTER_AREA)
            st = stats(a); st["cls"] = ("hot_" if hot else "norm_") + str(gmap.get(f.stem)); st["id"] = f"{f.stem}_{i}"
            st["reason"] = (s.get("reason") or "")[:20]
            rows.append(st); imgs[st["id"]] = a
    return pd.DataFrame(rows), imgs


def main():
    rng = np.random.default_rng(1)
    R, Ri = load_raptor()
    T, Ti = train_modules()
    for name, D, I in (("raptor", R, Ri), ("train", T, Ti)):
        for c, g in D.groupby("cls"):
            ids = g.id.values[rng.permutation(len(g))[:48]]
            arrs = [I[i] for i in ids]
            arrs = [cv2.resize(a, (40, 24), interpolation=cv2.INTER_AREA) if a.shape != (24, 40) else a for a in arrs]
            cv2.imencode(".png", montage(arrs))[1].tofile(str(OUT / f"{name}_{c}.png"))
    cols = ["hot_area", "n_blobs", "big_frac", "big_ar", "cx", "cy", "peak_z", "p99_med"]
    S = pd.concat([R.assign(src="raptor"), T.assign(src="train")]).groupby(["src", "cls"])[cols].median().round(3)
    S["n"] = pd.concat([R.assign(src="raptor"), T.assign(src="train")]).groupby(["src", "cls"]).size()
    S.to_csv(OUT / "stats.csv")
    print(S.to_string())


if __name__ == "__main__":
    main()
