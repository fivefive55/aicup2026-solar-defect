"""連拍檢查（只用程式統計，不看影像）：測試偽彩色 IR 是否按編號連續、相鄰編號的畫面有多像。
對照：訓練集同組相鄰影格、隨機兩張。相似度 = 64×64 灰階縮圖的相關係數；另外算 ORB 特徵配對後的單應矩陣內點比例。
  python tools/seq_check.py
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "pack5080"))
from seg_utils import is_pseudo_color  # noqa: E402

TEST = PROJ / "data" / "9_30_test_set" / "test" / "IR" / "image"
TRAIN = PROJ / "data" / "9_16_train_set" / "train" / "IR" / "image"
orb = cv2.ORB_create(1500)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def gray(p):
    a = np.asarray(Image.open(p).convert("L"))
    return a


def thumb(a):
    t = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (t - t.mean()) / (t.std() + 1e-6)


def inl(a, b):
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return 0.0
    m = bf.match(da, db)
    if len(m) < 10:
        return 0.0
    pa = np.float32([ka[x.queryIdx].pt for x in m]); pb = np.float32([kb[x.trainIdx].pt for x in m])
    H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 5.0)
    return float(mask.sum()) / len(m) if mask is not None else 0.0


def pairs_stats(name, pairs, cache):
    c, h = [], []
    for x, y in pairs:
        for p in (x, y):
            if p not in cache:
                cache[p] = gray(p)
        c.append(float(thumb(cache[x]) @ thumb(cache[y]) / 4096)); h.append(inl(cache[x], cache[y]))
    c, h = np.array(c), np.array(h)
    print(f"{name}: n={len(c)} 縮圖相關 中位數 {np.median(c):.2f}（>0.8 佔 {np.mean(c > 0.8):.2f}）；"
          f"單應內點比例 中位數 {np.median(h):.2f}（>0.3 佔 {np.mean(h > 0.3):.2f}）")
    return c, h


def main():
    rng = np.random.default_rng(0)
    files = sorted(TEST.glob("*.*"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    pc = {p: is_pseudo_color(np.asarray(Image.open(p).convert("RGB"))) for p in files}
    ids = [int(re.findall(r"\d+", p.stem)[-1]) for p in files if pc[p]]
    runs, cur = [], [ids[0]]
    for i in ids[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            runs.append(cur); cur = [i]
    runs.append(cur)
    L = [len(r) for r in runs]
    print(f"測試 IR {len(files)} 張，偽彩色 {len(ids)} 張；連續編號段 {len(runs)} 段，長度 中位數 {np.median(L):.0f}、最大 {max(L)}；"
          f"長度 1 的 {sum(x == 1 for x in L)} 段")
    cache = {}
    ps = [p for p in files if pc[p]]
    byid = {int(re.findall(r"\d+", p.stem)[-1]): p for p in ps}
    adj = [(byid[i], byid[i + 1]) for i in ids if i + 1 in byid]
    pairs_stats("測試偽彩色 相鄰編號", adj[:150], cache)
    rnd = [tuple(rng.choice(len(ps), 2, replace=False)) for _ in range(100)]
    pairs_stats("測試偽彩色 隨機兩張", [(ps[a], ps[b]) for a, b in rnd], cache)
    tr = sorted(TRAIN.glob("*.*"))
    tadj = [(tr[i], tr[i + 1]) for i in rng.choice(len(tr) - 1, 100, replace=False)]
    pairs_stats("訓練 IR 相鄰檔名", tadj, {})


if __name__ == "__main__":
    main()
