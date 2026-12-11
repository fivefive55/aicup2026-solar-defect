"""E4 成因分類器：用 GT 框的特徵分成因，再選固定句子，估代理 F1_TEXT。

  python tools/cause_classifier.py      # 先跑 tools/cause_features.py → reports/exp_E4_cause.md

成因類別（依 E3：G01、G02 的 hotspot 句子分不開，合成一類）
  hotspot：internal（G01+G02 內部隱裂／電性異常）、bypass（G03 旁路二極體）、crackhot（G04 破裂造成發熱）
  crack  ：surface（G01 表層破損）、through（G04 破裂波及導電）、impact（G07 外物衝擊）

方法：
  rule   ：另一個模態有異常 → G04；hotspot 熱區比例大 → bypass；crack 框內亮度變化大 → impact
  lr_f   ：class-balanced logistic regression，只用物理／幾何特徵（f_）
  lr_fs  ：再加場景外觀特徵（s_）
切法：
  group：5 折整組留出（data/folds.csv）。某成因只在一個 group 出現時，留出那折就學不到，這是新場景的情況。
  block：每個 group 內依 frame_id 排序切 5 段，第 k 段合起來當第 k 折（同場景、不同影格）。
選句：每個異常依分類機率，從「各類代表句 + 避險句」選期望分數最高的一句（分數矩陣來自 E3 的 BERTScore 模擬）。
代理 F1_TEXT：假設每個 GT 異常都配對到，7 個代理成因（group:label）各自平均後取調和平均。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from reason_matrix import collect  # noqa: E402

CLS = {
    "hotspot": {"internal": ("G01", "G02"), "bypass": ("G03",), "crackhot": ("G04",)},
    "crack": {"surface": ("G01",), "through": ("G04",), "impact": ("G07",)},
}
SENT = {   # E3「模擬最高」句；internal 用 G02 的（對 G01 也有 0.664）
    "hotspot": {"internal": "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。",
                "bypass": "疑似旁路二極體動作或電池串內部故障，使該區段發電異常。",
                "crackhot": "推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。"},
    "crack": {"surface": "模組表面局部受損破裂，結構完整性下降。",
              "through": "該模組面板出現破裂，結構損傷波及內部導電結構。",
              "impact": "模組表面裂紋清楚可見，研判係外部衝擊所導致的破裂。"},
}
REPS, M, SEED = 400, 5, 0


def to_class(label, group):
    for k, gs in CLS[label].items():
        if group in gs:
            return k
    return None


def score_matrix():
    """S[label][sentence][cause] = 送這句、真正成因是 cause 時的模擬 BERTScore（m=5 參考取最高）。"""
    npz = np.load(PROJ / "reports" / "reason_matrix.npz", allow_pickle=True)
    hedge = json.loads((PROJ / "reports" / "reasons_hedge.json").read_text(encoding="utf-8"))
    sc = collect()
    rng = np.random.default_rng(SEED)
    S = {}
    for lab in CLS:
        Mx, sents = npz[f"{lab}_M"], list(npz[f"{lab}_sents"])
        idx = {s: i for i, s in enumerate(sents)}
        refs = defaultdict(list)
        for (l, s), cs in sc.items():
            if l == lab:
                for c in cs:
                    refs[c].append(idx[s])
        cands = {**SENT[lab], "hedge": hedge[lab]}
        S[lab] = {}
        for name, s in cands.items():
            i = idx[s]
            S[lab][name] = {}
            for c, ref in refs.items():
                pool = [j for j in ref if j != i]
                k = min(M, len(pool))
                S[lab][name][c] = float(np.mean([Mx[i, rng.choice(pool, k, replace=False)].max()
                                                 for _ in range(REPS)]))
    return S


def rule(df):
    out = []
    for _, r in df.iterrows():
        if r.f_other > 0:
            out.append("crackhot" if r.label == "hotspot" else "through")
        elif r.label == "hotspot":
            out.append("bypass" if r.f_hot_frac > 0.15 else "internal")
        else:
            out.append("impact" if r.f_in_std > 33 else "surface")
    return out


def block_folds(df):
    """每個 group 內依 frame_id 排序，影格平均切 5 段。"""
    fr = df[["frame_id", "group"]].drop_duplicates().sort_values("frame_id")
    m = {}
    for g, x in fr.groupby("group"):
        ids = list(x.frame_id)
        for i, f in enumerate(ids):
            m[f] = 1 + i * 5 // len(ids)
    return df.frame_id.map(m)


def run_lr(df, cols, fold_col):
    """回傳每列的機率 dict（只含該 label 的類別；訓練折沒看過的類別機率 0）。"""
    probs = [None] * len(df)
    for lab, classes in CLS.items():
        sub = df[df.label == lab]
        for k in sorted(sub[fold_col].unique()):
            tr, te = sub[sub[fold_col] != k], sub[sub[fold_col] == k]
            seen = sorted(tr.y.unique())
            if len(seen) == 1:
                p = np.ones((len(te), 1))
            else:
                clf = make_pipeline(StandardScaler(),
                                    LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000))
                clf.fit(tr[cols].values, tr.y.values)
                p = clf.predict_proba(te[cols].values)
                seen = list(clf.classes_)
            for row, pr in zip(te.index, p):
                probs[df.index.get_loc(row)] = {c: (float(pr[seen.index(c)]) if c in seen else 0.0) for c in classes}
    return probs


def choose(S, lab, prob):
    """期望分數最高的句子；把類別機率攤到該類包含的代理成因上（按訓練筆數不重要，直接平均）。"""
    best, bv = None, -1
    for name, sc in S[lab].items():
        v = 0.0
        for k, p in prob.items():
            cs = [f"{g}:{lab}" for g in CLS[lab][k]]
            v += p * np.mean([sc[c] for c in cs])
        if v > bv:
            best, bv = name, v
    return best


def text_score(S, df, sents):
    per = defaultdict(list)
    for (_, r), s in zip(df.iterrows(), sents):
        per[r.cause].append(S[r.label][s][r.cause])
    m = {c: float(np.mean(v)) for c, v in per.items()}
    raw = len(m) / sum(1 / v for v in m.values())
    return m, raw, min(max((raw - 0.3) / 0.4, 0.0), 1.0)


def main():
    df = pd.read_csv(PROJ / "reports" / "e4_features.csv")
    df["y"] = [to_class(l, g) for l, g in zip(df.label, df.group)]
    df["block"] = block_folds(df)
    fcols = [c for c in df.columns if c.startswith("f_")]
    scols = fcols + [c for c in df.columns if c.startswith("s_")]
    S = score_matrix()
    causes = sorted(df.cause.unique())

    lines = ["# E4 成因分類器（用 GT 框的特徵；代理分數，只能比較自己的版本）", "",
             f"異常 {len(df)} 個。成因類別和方法見 `tools/cause_classifier.py` 開頭。"
             "代理 F1_TEXT 假設每個 GT 異常都配對到，所以是**文字部分的上限**；定位漏掉的異常不算在內。", "",
             "## 句子 × 真正成因的模擬分數（m=5）", ""]
    for lab in CLS:
        cs = [c for c in causes if c.endswith(lab)]
        lines += [f"**{lab}**", "", "| 送出＼真正 | " + " | ".join(cs) + " |", "|---" * (len(cs) + 1) + "|"]
        for name in S[lab]:
            lines.append(f"| {name} | " + " | ".join(f"{S[lab][name][c]:.3f}" for c in cs) + " |")
        lines.append("")

    results = {}
    oracle = [choose(S, r.label, {r.y: 1.0}) for _, r in df.iterrows()]
    hedge = ["hedge"] * len(df)
    results["只送避險句"] = (None, hedge)
    results["成因全對（上限）"] = (None, oracle)
    rp = rule(df)
    results["rule"] = (rp, [choose(S, r.label, {p: 1.0}) for (_, r), p in zip(df.iterrows(), rp)])
    for split in ("fold", "block"):
        for name, cols in (("lr_f", fcols), ("lr_fs", scols)):
            pr = run_lr(df, cols, split)
            hard = [max(p, key=p.get) for p in pr]
            results[f"{name}／{'整組留出' if split == 'fold' else '組內切塊'}"] = (
                hard, [choose(S, r.label, p) for (_, r), p in zip(df.iterrows(), pr)])

    lines += ["## 分類正確率（每個代理成因的 recall）和代理 F1_TEXT", "",
              "| 方法 | " + " | ".join(causes) + " | 文字 raw | 代理 F1_TEXT |", "|---" * (len(causes) + 3) + "|"]
    for name, (hard, sents) in results.items():
        m, raw, f1 = text_score(S, df, sents)
        rec = []
        for c in causes:
            x = df.cause == c
            rec.append("—" if hard is None else f"{np.mean([h == y for h, y, xx in zip(hard, df.y, x) if xx]):.2f}")
        lines.append(f"| {name} | " + " | ".join(rec) + f" | {raw:.3f} | **{f1:.3f}** |")
        lines.append("| 　各類文字分數 | " + " | ".join(f"{m[c]:.3f}" for c in causes) + " | | |")
    lines += ["", "註：「整組留出」時 G02、G03、G07 這些只出現在一個 group 的成因，訓練折看不到，"
              "LR 只能猜成其他類，這是遇到新場景時的情況；rule 沒有訓練，兩種切法結果相同"
              "（但門檻是看全部資料定的，有樂觀偏差）。", ""]
    # 門檻離分布多遠：沒有另一模態異常的那些，各成因的範圍
    lines += ["## 規則門檻的餘裕（只看 f_other = 0 的異常）", "",
              "| 成因 | 筆數 | f_hot_frac 最小／5%／95%／最大 | f_in_std 最小／5%／95%／最大 |", "|---|---|---|---|"]
    q = lambda v: "／".join(f"{x:.3f}" if abs(x) < 10 else f"{x:.1f}" for x in np.percentile(v, [0, 5, 95, 100]))
    for c in causes:
        x = df[(df.cause == c) & (df.f_other == 0)]
        if len(x):
            lines.append(f"| {c} | {len(x)} | {q(x.f_hot_frac)} | {q(x.f_in_std)} |")
    lines += ["", "門檻：hotspot 的 f_hot_frac > 0.15 → bypass；crack 的 f_in_std > 33 → impact。", ""]

    # 測試時「另一個模態有沒有異常」來自偵測結果，會出錯：模擬漏抓（有→沒有）和誤報（沒有→有）
    lines += ["## 另一模態偵測出錯時（rule，重複 50 次的平均）", "",
              "| 漏抓率 | 誤報率 | 代理 F1_TEXT | 若改成「另一模態沒異常時送避險句」 |", "|---|---|---|---|"]
    rng = np.random.default_rng(1)
    for miss, fa in ((0, 0), (0.1, 0.02), (0.2, 0.05), (0.3, 0.1), (0.5, 0.1)):
        a, b = [], []
        for _ in range(50):
            d2 = df.copy()
            u = rng.random(len(d2))
            has = d2.f_other > 0
            d2["f_other"] = np.where(has, (u >= miss).astype(int), (u < fa).astype(int))
            rp2 = rule(d2)
            s1 = [choose(S, r.label, {p: 1.0}) for (_, r), p in zip(d2.iterrows(), rp2)]
            s2 = [s if o > 0 else ("hedge" if p in ("internal", "surface") else s)
                  for s, o, p in zip(s1, d2.f_other, rp2)]
            a.append(text_score(S, d2, s1)[2])
            b.append(text_score(S, d2, s2)[2])
        lines.append(f"| {miss:.0%} | {fa:.0%} | {np.mean(a):.3f} | {np.mean(b):.3f} |")
    lines.append("")

    lines += ["## 特徵中位數（依代理成因）", "",
              df.groupby("cause")[["f_other", "f_hot_frac", "f_z_mean", "f_in_std", "f_aspect",
                                   "f_n_EO", "s_gray_mean_EO"]].median().round(3).to_markdown(), ""]
    dst = PROJ / "reports" / "exp_E4_cause.md"
    dst.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
