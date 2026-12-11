"""11/28 Gemini 審查後：bag_fuse.py 的 λ=0.5 讓 q 幾乎只靠 dst（+1.28、dsup p 只 +0.07）；λ=50 權重平均（p +0.37、dst +0.43），
留一袋誤差兩者一樣（0.047 vs 0.049），資料分不出誰對 → 只動兩種 λ 都同意的框（共識）。
輸出（key, idx, q）：
  results/bag_test_qmax.csv：q = max(q_λ0.5, q_λ50)，用在「刪」（兩個都說低才刪）
  results/bag_test_qmin.csv：q = min(...)，用在「加」（兩個都說高才加）
  python tools/bag_cons.py
"""
import runpy
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

PROJ = Path(__file__).resolve().parent.parent
src = (PROJ / "tools" / "bag_fuse.py").read_text(encoding="utf-8")
src = src[: src.index("th = minimize")]           # 只要特徵、袋子和損失，不寫 bag_fuse 的輸出
src = src.replace("Path(__file__).resolve().parent.parent", repr(str(PROJ)).join(["Path(", ")"]))
g = {}
exec(compile(src, "bag_fuse_head", "exec"), g)
qs = []
for lam in (0.5, 50):
    th = minimize(lambda t: g["loss"](t, lam), np.r_[-3.0, np.zeros(len(g["FE"]))], method="L-BFGS-B").x
    print(f"λ {lam}: " + " ".join(f"{c} {w:+.2f}" for c, w in zip(g["FE"], th[1:])))
    qs.append(g["q_of"](th))
d = g["d"]
for name, q in (("qmax", np.maximum(*qs)), ("qmin", np.minimum(*qs))):
    d.assign(q=q)[["key", "idx", "q"]].to_csv(PROJ / "results" / f"bag_test_{name}.csv", index=False)
    print(f"→ results/bag_test_{name}.csv")
