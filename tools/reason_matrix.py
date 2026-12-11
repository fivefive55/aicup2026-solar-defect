"""E3 文字：訓練句 BERTScore 矩陣、分群、選句模擬、跨類矩陣（統整.md 的 E3）。

- 設定和官方相同（kit README 7.3）：bert-base-chinese、第 8 層、zh、rescale、不用 IDF。
- M[i, j] = 以句 i 為候選、句 j 為參考的 F1。官方對多個參考取 F1 最高值，所以「對一組參考的分數」= max_j M[i, j]。
- 代理成因類別 = group:label（GT 的 reason 屬於哪個 group）。只能當參考，不是官方分類。
- 選句模擬：每類隨機抽 m 句當參考（不含候選句本身），重複 R 次，記平均和第 10 百分位。

輸出：reports/reason_matrix.npz、reports/reason_clusters.csv、reports/exp_E3_text.md
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

PROJ = Path(__file__).resolve().parent.parent
TRAIN = PROJ / "data" / "9_16_train_set" / "train"
REPS, MS, SEED = 200, (3, 5, 10), 0


def collect():
    with open(PROJ / "data" / "folds.csv", encoding="utf-8") as fh:
        groups = {r["frame_id"]: r["group"] for r in csv.DictReader(fh)}
    sent_causes = defaultdict(lambda: defaultdict(int))   # (label, sent) -> {cause: count}
    for mod in ("EO", "IR"):
        for lf in sorted((TRAIN / mod / "label").glob("*.json")):
            for s in json.loads(lf.read_text(encoding="utf-8"))["shapes"]:
                if s["label"] in ("hotspot", "crack"):
                    sent_causes[(s["label"], s["reason"].strip())][f"{groups[lf.stem]}:{s['label']}"] += 1
    return sent_causes


def pair_matrix(scorer, sents):
    n = len(sents)
    cands = [sents[i] for i in range(n) for _ in range(n)]
    refs = [sents[j] for _ in range(n) for j in range(n)]
    _, _, F = scorer.score(cands, refs, batch_size=128)
    return F.numpy().reshape(n, n)


def simulate(M, cand, ref_idx, rng):
    """候選句 cand 對類別參考 ref_idx 的模擬分數（每次抽 m 句、取最高）。回傳 {m: (mean, p10)}。"""
    pool = [j for j in ref_idx if j != cand]
    out = {}
    for m in MS:
        if len(pool) == 0:
            out[m] = (float("nan"), float("nan"))
            continue
        k = min(m, len(pool))
        v = [M[cand, rng.choice(pool, k, replace=False)].max() for _ in range(REPS)]
        out[m] = (float(np.mean(v)), float(np.percentile(v, 10)))
    return out


def main():
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh",
                        rescale_with_baseline=True)
    sent_causes = collect()
    rng = np.random.default_rng(SEED)
    md = ["# E3 文字：BERTScore 矩陣、分群、選句（代理分數，只能比較自己的版本）", "",
          f"設定：官方 BERTScore（bert-base-chinese、第 8 層、rescale）。模擬：每類抽 m∈{MS} 句參考、取最高，重複 {REPS} 次；"
          "表中「模擬」欄是 m=5 的平均／第 10 百分位。候選句不會當自己的參考。", ""]
    npz, cluster_rows = {}, []

    for label in ("crack", "hotspot"):
        sents = sorted(s for (lab, s) in sent_causes if lab == label)
        causes = sorted({c for s in sents for c in sent_causes[(label, s)]})
        cls_idx = {c: [i for i, s in enumerate(sents) if c in sent_causes[(label, s)]] for c in causes}
        print(label, len(sents), "句", {c: len(v) for c, v in cls_idx.items()}, flush=True)
        M = pair_matrix(scorer, sents)
        npz[f"{label}_M"] = M
        npz[f"{label}_sents"] = np.array(sents, dtype=object)

        # 分群：距離 = 1 - 對稱化的 F1
        S = (M + M.T) / 2
        D = np.clip(1 - S, 0, None)
        np.fill_diagonal(D, 0)
        Z = linkage(squareform(D, checks=False), method="average")
        md += [f"## {label}（{len(sents)} 句；代理成因類別 {len(causes)} 個：" +
               "、".join(f"{c} {len(v)} 句" for c, v in cls_idx.items()) + "）", ""]

        # 類內／類間平均相似度
        md += ["### 類內和類間的平均 F1（列 = 候選句所屬類別，欄 = 參考類別，不含自己對自己）", "",
               "| 候選＼參考 | " + " | ".join(causes) + " |", "|---" * (len(causes) + 1) + "|"]
        for a in causes:
            row = []
            for b in causes:
                vals = [M[i, j] for i in cls_idx[a] for j in cls_idx[b] if i != j]
                row.append(f"{np.mean(vals):.3f}" if vals else "—")
            md.append(f"| {a} | " + " | ".join(row) + " |")
        md.append("")

        # 分群和代理類別的對照
        md += ["### 階層式分群（average linkage）和代理類別的對照", ""]
        for k in range(2, 7):
            lab_k = fcluster(Z, k, criterion="maxclust")
            table = defaultdict(lambda: defaultdict(int))
            for i, s in enumerate(sents):
                main_c = max(sent_causes[(label, s)], key=sent_causes[(label, s)].get)
                table[lab_k[i]][main_c] += 1
            parts = ["群" + str(c) + "{" + ", ".join(f"{cc}:{n}" for cc, n in sorted(v.items())) + "}"
                     for c, v in sorted(table.items())]
            md.append(f"- k={k}：" + "；".join(parts))
            if k in (3, 5):
                for i, s in enumerate(sents):
                    cluster_rows.append((label, k, int(lab_k[i]), ";".join(sorted(sent_causes[(label, s)])), s))
        md.append("")

        # 選句：每個代理類別，三種準則各挑一句
        md += ["### 每個代理類別的選句（候選：同 label 的全部句子）", "",
               "| 類別 | 準則 | 句子 | 對本類平均 | 對本類最低 | 模擬 m=5 平均／p10 |", "|---|---|---|---|---|---|"]
        chosen = {}
        for c in causes:
            ref = cls_idx[c]
            stats = []
            for i in range(len(sents)):
                r = [M[i, j] for j in ref if j != i]
                if not r:
                    continue
                stats.append((i, float(np.mean(r)), float(np.min(r))))
            by_mean = max(stats, key=lambda t: t[1])
            by_min = max(stats, key=lambda t: (t[2], t[1]))
            sims = {i: simulate(M, i, ref, rng) for i, _, _ in sorted(stats, key=lambda t: -t[1])[:15]}
            by_sim = max(sims, key=lambda i: sims[i][5][0])
            chosen[c] = by_sim
            for name, i in (("平均最高", by_mean[0]), ("最低最高", by_min[0]), ("模擬最高", by_sim)):
                st = next(t for t in stats if t[0] == i)
                sm = sims.get(i) or simulate(M, i, ref, rng)
                md.append(f"| {c} | {name} | {sents[i]} | {st[1]:.3f} | {st[2]:.3f} | {sm[5][0]:.3f}／{sm[5][1]:.3f} |")
        md.append("")

        # 跨類：A 類選定句對 B 類參考的模擬分數（m=5 平均）
        md += ["### 跨類分數：列 = 送出的句子（各類的模擬最高句），欄 = 真正的成因類別（m=5 模擬平均）", "",
               "| 送出＼真正 | " + " | ".join(causes) + " |", "|---" * (len(causes) + 1) + "|"]
        for a in causes:
            row = [f"{simulate(M, chosen[a], cls_idx[b], rng)[5][0]:.3f}" for b in causes]
            md.append(f"| {a} 的句子 | " + " | ".join(row) + " |")
        md.append("")

        # 避險句：對所有類別「模擬分數最低值」最高的句子
        best = None
        for i in range(len(sents)):
            worst = min(simulate(M, i, cls_idx[c], rng)[5][0] for c in causes)
            if best is None or worst > best[1]:
                best = (i, worst)
        md += [f"### 避險句（對每一類的模擬平均都盡量高）", "",
               f"- {sents[best[0]]}：各類最低 {best[1]:.3f}", "",
               "各類分數：" + "、".join(f"{c} {simulate(M, best[0], cls_idx[c], rng)[5][0]:.3f}" for c in causes), ""]

    np.savez(PROJ / "reports" / "reason_matrix.npz", **npz)
    with open(PROJ / "reports" / "reason_clusters.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "k", "cluster", "proxy_causes", "sentence"])
        w.writerows(cluster_rows)
    (PROJ / "reports" / "exp_E3_text.md").write_text("\n".join(md), encoding="utf-8")
    print("完成：reports/exp_E3_text.md")


if __name__ == "__main__":
    main()
