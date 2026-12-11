"""11/28 Fable：灰階保險「分散版」。v69 的修框前底稿（v47＋dsup 1–600 改標）＋原本 55 片保險（results/insure_gray_55.csv），
再在「還沒有任何灰階 hotspot 的灰階影像」每張加 1 片，最後修框（part、drop 0.3、只 EO 超取樣＝v69 設定）。
  --n 0 應該和 v69 位元相同（自我檢查）
  python tools/insure_spread.py --n 150 --out submissions/solar_v70_spread150.json
  python tools/insure_spread.py --n 150 --rank random --out submissions/solar_v70_rand150.json
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from mask_refine import refine_all  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, required=True, help="新增幾片（每張 1 片）")
ap.add_argument("--out", required=True)
ap.add_argument("--rank", choices=["dsup", "random"], default="dsup")
ap.add_argument("--seed", type=int, default=20261129)
ap.add_argument("--base", default=str(PROJ / "submissions" / "base_v69_noins.json"))
ap.add_argument("--pc-drop-dsup-q", type=float, default=None, help="偽彩色：dsup 1–600 中 q < 這個值的改回 panel（Fable 11/28 探針①）")
ap.add_argument("--pc-add-q", type=float, default=None, help="偽彩色：v25、dsup 都沒選、q ≥ 這個值的改標 hotspot（探針②）")
ap.add_argument("--pc-drop-v25-q", type=float, default=None, help="偽彩色：v25 已選中 q < 這個值的改回 panel（探針③）")
ap.add_argument("--q-file", default="bag_test.csv", help="results/ 底下的 q 表（11/28 共識版：刪用 bag_test_qmax.csv、加用 bag_test_qmin.csv，見 tools/bag_cons.py）")
ap.add_argument("--q-file-add", default=None, help="加框另用這個 q 表（11/30 組合版：刪 qmax、加 qmin）；不給就用 --q-file")
a = ap.parse_args()

d = json.loads(Path(a.base).read_text(encoding="utf-8"))
v53 = json.loads((PROJ / "submissions" / "solar_v53_dsup.json").read_text(encoding="utf-8"))
full = pd.read_csv(PROJ / "results" / "dsup_gray_test.csv")
gray_keys = set(full.key)
assert all([o["points"] for o in d[k]] == [o["points"] for o in v53[k]] for k in gray_keys), "灰階影像的框和 v53 不同"
hot = next(o for v in d.values() for o in v if o["label"] == "hotspot")
out = copy.deepcopy(d)

# 1) 原本 55 片
ins55 = pd.read_csv(PROJ / "results" / "insure_gray_55.csv")
for k, i in zip(ins55.key, ins55.idx):
    o = out[k][i]; assert o["label"] == "solar_panel"
    o["label"] = "hotspot"; o["reason"] = hot["reason"]; o["_ins"] = 1   # 修框後記位置（11/30：v75 拿掉它們 F1_TEXT 歸零）

# 2) 每張未覆蓋的灰階影像加 1 片
covered = {k for k in gray_keys if any(o["label"] == "hotspot" for o in out[k])}
area = {(k, i): abs(cv2.contourArea(np.array(o["points"], np.float32))) for k in gray_keys for i, o in enumerate(out[k])}
med = {k: float(np.median([area[(k, i)] for i in range(len(out[k]))])) for k in gray_keys if out[k]}
S = full[~full.key.isin(covered)].copy()
S = S[[out[k][i]["label"] == "solar_panel" and len(out[k]) >= 6 and area[(k, i)] >= 0.5 * med[k] for k, i in zip(S.key, S.idx)]]
if a.rank == "dsup":
    S = S.sort_values("p", ascending=False).groupby("key").head(1).sort_values("p", ascending=False)
else:
    rng = np.random.default_rng(a.seed)
    S = S.assign(r=rng.random(len(S))).sort_values("r").groupby("key").head(1).sort_values("r")
eligible = len(S)
S = S.head(a.n)
for k, i in zip(S.key, S.idx):
    o = out[k][i]; assert o["label"] == "solar_panel"
    o["label"] = "hotspot"; o["reason"] = hot["reason"]
if a.n:
    S[["key", "idx", "p"]].to_csv(PROJ / "results" / f"insure_spread_{a.rank}{a.n}.csv", index=False)

# 3) 偽彩色 q 探針（q 來自 tools/bag_fuse.py → results/bag_test.csv；idx 對應修框前底稿）
if a.pc_drop_dsup_q is not None or a.pc_add_q is not None or a.pc_drop_v25_q is not None:
    d6 = pd.read_csv(PROJ / "results" / "p_dsupL_1_600.csv"); D6 = set(zip(d6.key, d6.idx))

    def load_q(f):
        Q = pd.read_csv(PROJ / "results" / f).merge(
            pd.read_csv(PROJ / "results" / "v25_pc_rank.csv")[["key", "idx", "v25_hot"]], on=["key", "idx"])
        Q["dsup"] = [(k, i) in D6 for k, i in zip(Q.key, Q.idx)]
        assert all(len(out[k]) == m for k, m in Q.groupby("key").size().items()), "偽彩色框數和 q 表不同"
        return Q
    Q = load_q(a.q_file)
    QA = load_q(a.q_file_add) if a.q_file_add else Q
    sel = {}
    if a.pc_drop_dsup_q is not None:
        sel["drop_dsup"] = Q[Q.dsup & (Q.q < a.pc_drop_dsup_q)]
    if a.pc_drop_v25_q is not None:
        sel["drop_v25"] = Q[Q.v25_hot & (Q.q < a.pc_drop_v25_q)]
    if a.pc_add_q is not None:
        sel["add"] = QA[~QA.v25_hot & ~QA.dsup & (QA.q >= a.pc_add_q)]
    for name, s in sel.items():
        for k, i in zip(s.key, s.idx):
            o = out[k][i]
            if name == "add":
                assert o["label"] == "solar_panel"; o["label"] = "hotspot"; o["reason"] = hot["reason"]
            else:
                assert o["label"] == "hotspot"; o["label"] = "solar_panel"; o.pop("reason", None)
        s[["key", "idx", "q"]].to_csv(PROJ / "results" / f"pcq_{name}_{Path(a.out).stem}.csv", index=False)
        print(f"偽彩色 {name}：{len(s)} 片（q {s.q.min():.3f}–{s.q.max():.3f}）")

out = refine_all(out, PROJ / "data" / "9_30_test_set", mode="part", drop=0.3, ss="eo")
ins_pos = []
for k, objs in out.items():
    for i, o in enumerate(objs):
        if o.pop("_ins", None):
            ins_pos.append((k, i))
assert len(ins_pos) == len(ins55), "修框後保險片數量不對"
pd.DataFrame(ins_pos, columns=["key", "idx"]).to_csv(PROJ / "results" / f"ins55_pos_{Path(a.out).stem}.csv", index=False)
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in out.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
cov2 = {k for k in gray_keys if any(o["label"] == "hotspot" for o in out[k])}
print(f"[{a.rank}] 未覆蓋可選 {eligible} 張，加 {len(S)} 片（dsup {S.p.min() if len(S) else float('nan'):.2f}–{S.p.max() if len(S) else float('nan'):.2f}）；"
      f"灰階覆蓋 {len(covered)} → {len(cov2)} 張 → {a.out}：{n}")
