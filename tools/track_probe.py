"""12/02：灰階實體模組軌跡探針（results/gg2_track.csv，tools/gg_tracks2.py 產生）。
A：--a-tracks 的軌跡成員（目前是 panel 的）全部改標 hotspot → hotspot 通道量命中。
B：--b-tracks 的軌跡成員 panel 框刪掉 → panel 通道量（真熱點的 panel 框是 FP，刪了 panel 會升）。
--keep：只改標（定案用），等於 A，不做 B。reason 用 --reason-from 那片保險框的 reason（灰階類別）。
  python tools/track_probe.py --src submissions/solar_v98_v97ins.json --out submissions/solar_v102_trk1.json \
      --a-tracks "test/IR/image/test_101.jpg#3" --b-tracks "test/IR/image/test_176.jpg#69"
"""
import argparse
import json
from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--a-tracks", default="")
ap.add_argument("--b-tracks", default="")
a = ap.parse_args()

d = json.loads(Path(a.src).read_text(encoding="utf-8"))
T = pd.read_csv(PROJ / "results/gg2_track.csv")
ins = pd.read_csv(PROJ / "results/ins55_pos_solar_v86_v84add152.csv")
k0, i0 = ins.key.iloc[0], int(ins.idx.iloc[0])
reason = d[k0][i0].get("reason")
assert d[k0][i0]["label"] == "hotspot" and reason, "保險框 reason 取不到"
A = [t for t in a.a_tracks.split(",") if t]
B = [t for t in a.b_tracks.split(",") if t]
assert not set(A) & set(B)
log = []
nA = nB = 0
for t in A:
    m = T[T.track == t]
    assert len(m), t
    for k, i in zip(m.key, m.idx):
        o = d[k][int(i)]
        if o["label"] == "solar_panel":
            o["label"] = "hotspot"; o["reason"] = reason; nA += 1
            log.append(("A", t, k, int(i)))
dele = {}
for t in B:
    m = T[T.track == t]
    assert len(m), t
    for k, i in zip(m.key, m.idx):
        if d[k][int(i)]["label"] == "solar_panel":
            dele.setdefault(k, set()).add(int(i))
            log.append(("B", t, k, int(i)))
for k, s in dele.items():
    d[k] = [o for j, o in enumerate(d[k]) if j not in s]
    nB += len(s)
stem = Path(a.out).stem
pd.DataFrame(log, columns=["ch", "track", "key", "idx"]).to_csv(PROJ / f"results/trackprobe_{stem}.csv", index=False)
Path(a.out).write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), encoding="utf-8")
n = {c: sum(o["label"] == c for v in d.values() for o in v) for c in ("solar_panel", "hotspot", "crack")}
print(f"A 改標 {nA} 片（{len(A)} 條）；B 刪 panel {nB} 片（{len(B)} 條）→ {a.out}：{n}")
