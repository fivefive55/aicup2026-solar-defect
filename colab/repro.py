"""Colab／Linux 重現驅動程式（12/04）。在專案根目錄執行：

  python colab/repro.py chain               # A：用附上的中間檔，v25 → v106，逐版核對 SHA256（只用 CPU，約 35 分鐘）
  python colab/repro.py upstream            # B：從 YOLO 權重和官方資料重做上游（v10 → v25 → v47 → v53、DINOv2 名單），
                                            #    在 work_up/ 裡做，每一步和附上的檔比對（建議 GPU，約 1–2 小時）
  python colab/repro.py upstream --then-chain   # B 做完後，用 B 重做的檔接著跑 A 的鏈到 v106
  python colab/repro.py train               # C（選做）：從頭訓練 YOLO 再推論，和原預測檔比對（GPU，數小時）
  python colab/repro.py check <json>        # 用官方 kit 檢查提交檔格式

資料：官方資料放在 data/（或用 --data 指到別處，會建立連結）：
  data/9_16_train_set/train/{EO,IR}/...、data/9_30_test_set/test/{EO,IR}/image/*.jpg、
  data/SolarDefectDataset_supplement/train_groups.csv、data/author-kit_1012/make_submission.py
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = json.loads((ROOT / "colab" / "expected.json").read_text(encoding="utf-8"))
PY = sys.executable
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

# A：v25 → v106（命令都在 12/04 乾淨副本重跑過，雜湊一致）
CHAIN = [
    ("分折（crack_map、修框要用）", ["tools/make_folds.py"], "data/folds.csv"),
    ("v47 補裂紋", ["tools/add_crack.py", "--src", "submissions/solar_v25_topk4.json", "--th", "0.1", "--out", "submissions/solar_v47_final.json"], "submissions/solar_v47_final.json"),
    ("v53 DINOv2 名單（灰階框檢查用）", ["tools/list_probe.py", "--A", "results/p_dsup300.csv", "--B", "results/p_dsup600.csv", "--out", "submissions/solar_v53_dsup.json"], "submissions/solar_v53_dsup.json"),
    ("base DINOv2 前 600 改標", ["tools/list_probe.py", "--A", "results/p_dsupL_1_600.csv", "--out", "submissions/base_v69_noins.json"], "submissions/base_v69_noins.json"),
    ("v69 灰階保險 55＋修框", ["tools/insure_gray.py", "--n", "55", "--base", "submissions/base_v69_noins.json", "--out", "submissions/solar_v69_prod600.json"], "submissions/solar_v69_prod600.json"),
    ("v86 偽彩色依 q 加減", ["tools/insure_spread.py", "--n", "0", "--pc-drop-dsup-q", "0.2", "--pc-drop-v25-q", "0.3", "--pc-add-q", "0.25", "--q-file", "bag_test_qmax.csv", "--q-file-add", "bag_test_qmin.csv", "--out", "submissions/solar_v86_v84add152.json"], "submissions/solar_v86_v84add152.json"),
    ("v97 灰階只留裂紋對位", ["tools/crack_map.py", "--src", "submissions/solar_v86_v84add152.json", "--out", "submissions/solar_v97_v86drop.json", "--drop-other-gray"], "submissions/solar_v97_v86drop.json"),
    ("v98 還原保險 55", ["tools/keep_ins.py", "--src", "submissions/solar_v97_v86drop.json", "--pos", "results/ins55_pos_solar_v86_v84add152.csv", "--out", "submissions/solar_v98_v97ins.json"], "submissions/solar_v98_v97ins.json"),
    ("v106 跨影格軌跡刪孤立熱點（最終）", ["tools/track_fill.py", "--src", "submissions/solar_v98_v97ins.json", "--out", "submissions/solar_v106_trackdrop.json", "--drop-below", "0.25", "--min-n", "5"], "submissions/solar_v106_trackdrop.json"),
]

# B：上游。(名稱, 命令, 要比對的輸出)。比對對象是 colab/expected.json 裡的原檔雜湊。
UPSTREAM = [
    CHAIN[0],
    ("YOLO 推論測試集", ["@yolo"], "results/x06_all100/out/test_pred_fall100.json"),
    ("模組特徵", ["tools/module_features.py"], None),
    ("hotspot LR（去可疑漏標）", ["tools/train_clean.py"], None),
    ("hotspot LR（場景版）", ["tools/train_scene.py"], None),
    ("v10", ["tools/apply_hotspot.py", "--pred", "results/x06_all100/out/test_pred_fall100.json", "--model", "models/hotspot_sceneclean_all.pkl", "--pseudo-model", "models/hotspot_clean_all.pkl", "--thr", "0.5", "--out", "submissions/solar_v10_all100.json"], "submissions/solar_v10_all100.json"),
    ("v22 測試集自我訓練", ["tools/self_train_test.py", "--src", "submissions/solar_v10_all100.json", "--out", "submissions/solar_v22_selftrain.json"], "submissions/solar_v22_selftrain.json"),
    ("v25 每張前 4", ["tools/self_train_test.py", "--src", "submissions/solar_v22_selftrain.json", "--topk", "4", "--out", "submissions/solar_v25_topk4.json"], "submissions/solar_v25_topk4.json"),
    ("偽彩色排名", ["tools/v25_rank.py"], "results/v25_pc_rank.csv"),
    ("裂紋機率", ["tools/crack_score.py", "--weights", "runs/seg_all100/last.pt", "--name", "all100"], "results/crack_score_all100.csv"),
    ("v47", CHAIN[1][1], CHAIN[1][2]),
    ("偽彩色特徵", ["tools/pc_feats_dump.py"], "results/pc_feats_all.csv"),
    ("DINOv2 嵌入：訓練 IR", ["tools/dino_sup.py", "embed-train"], None),
    ("DINOv2 嵌入：測試偽彩色", ["tools/dino_sup.py", "embed-test"], None),
    ("DINOv2 LR", ["tools/dino_sup.py", "fit"], "results/dsup_test.csv"),
    ("名次切層", ["tools/rank_layers.py", "--csv", "results/dsup_test.csv", "--col", "p", "--cuts", "0", "300", "600", "--prefix", "p_dsupL"], "results/p_dsupL_1_300.csv"),
    ("名次切層 1–600", ["tools/rank_layers.py", "--csv", "results/dsup_test.csv", "--col", "p", "--cuts", "0", "600", "--prefix", "p_dsupL"], "results/p_dsupL_1_600.csv"),
    ("v53", ["tools/list_probe.py", "--A", "results/p_dsupL_1_300.csv", "--B", "results/p_dsupL_301_600.csv", "--out", "submissions/solar_v53_dsup.json"], "submissions/solar_v53_dsup.json"),
    ("灰階舊分數", ["tools/gray_rank.py", "--model", "models/hotspot_sceneclean_all.pkl"], None),
    ("DINOv2 嵌入：測試灰階", ["tools/dsup_gray.py", "embed"], None),
    ("DINOv2 灰階 LR", ["tools/dsup_gray.py", "fit"], "results/dsup_gray_test.csv"),
]
# B 不重做、直接沿用附上檔案的中間檔（理由見 colab/README.md）
KEEP = ["results/bag_test_qmax.csv", "results/bag_test_qmin.csv", "results/pc2_track.csv"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:12]


def run(cmd, cwd, log):
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as L:
        L.write(f"\n### {' '.join(cmd)}\n"); L.flush()
        r = subprocess.run([PY] + cmd, cwd=cwd, env=ENV, stdout=L, stderr=subprocess.STDOUT)
    return r.returncode, time.time() - t0


def ref_path(rel):
    """原檔：程式包裡已有的中間檔放在原位置，其餘放在 colab/ref/。"""
    r = ROOT / "colab" / "ref" / rel
    return r if r.exists() else ROOT / rel


def csv_close(orig, new):
    """csv 雜湊不同時比內容：key/idx 集合要相同（順序不管），數值欄的最大差。回傳 (是否只差浮點, 說明)。"""
    import numpy as np
    import pandas as pd
    a, b = pd.read_csv(orig), pd.read_csv(new)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False, f"欄或列數不同（{a.shape} vs {b.shape}）"
    keys = [c for c in ("key", "idx") if c in a.columns]
    if keys:
        if set(map(tuple, a[keys].values.tolist())) != set(map(tuple, b[keys].values.tolist())):
            return False, "key/idx 集合不同"
        a, b = a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True)
    worst, col = 0.0, ""
    for c in a.columns:
        if c in keys:
            continue
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            d = np.abs(a[c].to_numpy(float) - b[c].to_numpy(float))
            d = float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
            if d > worst:
                worst, col = d, c
        elif (a[c].astype(str).to_numpy() != b[c].astype(str).to_numpy()).any():
            return False, f"{c} 欄內容不同"
    ok = worst < 0.01
    return ok, ("內容相同（只有換行或排序不同）" if worst == 0 else f"數值最大差 {worst:.1e}（{col}）")


def compare(base, rel, rows, name, dt):
    want = EXP.get(rel)
    p = base / rel
    if not p.exists():
        rows.append((name, rel, "—", want or "—", "❌ 沒產生")); return False
    got = sha(p)
    if want is None or got == want:
        rows.append((name, rel, got, want or "（無原檔）", "✅ 一致" if got == want else "—"))
        print(f"OK   {rel} {got} {dt:5.0f} 秒", flush=True)
        return True
    if rel.endswith(".csv") and ref_path(rel).exists():
        ok, why = csv_close(ref_path(rel), p)
        rows.append((name, rel, got, want, ("≈ " if ok else "⚠ ") + why))
        print(f"{'≈   ' if ok else 'DIFF'} {rel} {got}（原檔 {want}）{why} {dt:5.0f} 秒", flush=True)
        return ok
    rows.append((name, rel, got, want, "⚠ 不同"))
    print(f"DIFF {rel} {got}（原檔 {want}）{dt:5.0f} 秒", flush=True)
    return False


def report(rows, out):
    lines = ["| 步驟 | 檔案 | 重跑 SHA256 前 12 碼 | 原檔 | 結果 |", "|---|---|---|---|---|"]
    lines += [f"| {a} | `{b}` | {c} | {d} | {e} |" for a, b, c, d, e in rows]
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def link_data(base, data):
    d = base / "data"
    if data and not d.exists():
        d.symlink_to(Path(data).resolve(), target_is_directory=True)
    need = [d / "9_30_test_set" / "test" / "IR" / "image", d / "9_16_train_set" / "train"]
    miss = [str(x) for x in need if not x.exists()]
    if miss:
        sys.exit("找不到官方資料：" + "、".join(miss) + "（用 --data 指到放資料的資料夾）")


def chain(base, log):
    rows, bad = [], 0
    for name, cmd, out in CHAIN:
        print(f"▶ {name}", flush=True)
        if (base / out).exists():
            (base / out).unlink()   # 先刪掉，免得某一步沒寫出檔時比到附上的原檔
        rc, dt = run(cmd, base, log)
        if rc:
            print(f"  ✗ 失敗（exit {rc}），看 {log}"); rows.append((name, out, "—", EXP.get(out), f"❌ exit {rc}")); bad += 1; continue
        bad += not compare(base, out, rows, name, dt)
    return rows, bad


def yolo_dir(base, j):
    """pack5080/job_seg.py 用自己所在的資料夾當根目錄，所以把程式「複製」（不是連結）到 j，再用連結接上資料。"""
    (j / "data").mkdir(parents=True, exist_ok=True)
    for f in list((base / "pack5080").glob("*.py")) + [base / "colab" / "kit.py"]:
        shutil.copy(f, j / f.name)
    for name, src in (("test", base / "data" / "9_30_test_set" / "test"), ("yolo_seg", base / "data" / "yolo_seg")):
        if not (j / "data" / name).exists() and src.exists():
            (j / "data" / name).symlink_to(src.resolve(), target_is_directory=True)
    return j


def yolo_predict(base, log):
    """用附上的權重 runs/seg_all100/last.pt 推論測試集（偽彩色先轉灰階，conf 0.05、max_det 400）。"""
    j = yolo_dir(base, base / "_yolo")
    (j / "runs" / "seg_all100" / "weights").mkdir(parents=True, exist_ok=True)
    w = j / "runs" / "seg_all100" / "weights" / "last.pt"
    if not w.exists():
        shutil.copy(base / "runs" / "seg_all100" / "last.pt", w)
    rc, dt = run([str(j / "job_seg.py"), "predict", "--fold", "all", "--name", "seg_all100", "--imgsz", "1280"], j, log)
    dst = base / "results" / "x06_all100" / "out"
    dst.mkdir(parents=True, exist_ok=True)
    if rc == 0:
        shutil.copy(j / "out" / "test_pred_fall100.json", dst / "test_pred_fall100.json")
    return rc, dt


def yolo_train(log, epochs, batch):
    """C：從 Ultralytics 的 yolo11m-seg.pt 重新訓練（全部訓練資料、1280、100 epoch，原本在 RTX 5080 上約 6 小時），
    再推論測試集，和原本的預測檔比雜湊。可以中斷，再跑一次會從 last.pt 接著訓練。"""
    rows = []
    for name, cmd, out in (CHAIN[0], ("轉 YOLO 格式", ["tools/to_yolo_seg.py"], None)):
        if out and (ROOT / out).exists() and sha(ROOT / out) == EXP.get(out):
            continue
        if name == "轉 YOLO 格式" and (ROOT / "data" / "yolo_seg" / "all.yaml").exists():
            continue
        print(f"▶ {name}", flush=True)
        rc, dt = run(cmd, ROOT, log)
        if rc:
            sys.exit(f"{name} 失敗，看 {log}")
    j = yolo_dir(ROOT, ROOT / "_yolo_train")
    print(f"▶ 訓練 YOLO（{epochs} epoch、batch {batch}），進度看 {log.name}", flush=True)
    rc, dt = run([str(j / "job_seg.py"), "train", "--fold", "all", "--name", "seg_all100", "--patience", "0", "--model", "yolo11m-seg.pt",
                  "--imgsz", "1280", "--epochs", str(epochs), "--batch", str(batch)], j, log)
    if rc:
        sys.exit(f"訓練失敗（exit {rc}），看 {log}")
    rc, dt = run([str(j / "job_seg.py"), "predict", "--fold", "all", "--name", "seg_all100", "--imgsz", "1280"], j, log)
    got = sha(j / "out" / "test_pred_fall100.json") if rc == 0 else "—"
    want = EXP["results/x06_all100/out/test_pred_fall100.json"]
    note = "✅ 一致" if got == want else "⚠ 不同：" + pred_agreement(ROOT / "results/x06_all100/out/test_pred_fall100.json", j / "out" / "test_pred_fall100.json")
    rows.append(("重新訓練後推論測試集", "_yolo_train/out/test_pred_fall100.json", got, want, note))
    print(f"新權重：{j / 'runs' / 'seg_all100' / 'weights' / 'last.pt'}")
    return rows, int(got != want)


def make_workdir(w):
    """B 的工作資料夾。程式用 PROJ = 自己的上兩層，所以 tools／pack5080／colab 要「複製」進來；
    官方資料和權重用連結；results／submissions／models 從空的開始，只放手寫的成因句子。"""
    if w.exists():
        print(f"沿用 {w}（要從頭做就先刪掉）")
    w.mkdir(exist_ok=True)
    for name in ("tools", "colab"):
        shutil.copytree(ROOT / name, w / name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    (w / "pack5080").mkdir(exist_ok=True)
    for f in (ROOT / "pack5080").glob("*.py"):
        shutil.copy(f, w / "pack5080" / f.name)
    for name in ("runs", "data"):
        if not (w / name).exists():
            (w / name).symlink_to((ROOT / name).resolve(), target_is_directory=True)
    for name in ("results", "submissions", "models", "reports"):
        (w / name).mkdir(exist_ok=True)
    shutil.copy(ROOT / "reports" / "reasons_hedge.json", w / "reports" / "reasons_hedge.json")


def pred_agreement(orig, new):
    """兩份 YOLO 預測檔有多像：原本每個框在新檔裡找外接框 IoU 最高的一個。回傳一行說明。"""
    A = json.loads(Path(orig).read_text(encoding="utf-8")); B = json.loads(Path(new).read_text(encoding="utf-8"))

    def box(o):
        xs = [x for x, _ in o["points"]]; ys = [y for _, y in o["points"]]
        return min(xs), min(ys), max(xs), max(ys)

    def iou(a, b):
        w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
        if w <= 0 or h <= 0:
            return 0.0
        i = w * h
        return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)

    n = n9 = same = 0
    for k, objs in A.items():
        bb = [(box(o), o["label"]) for o in B.get(k, [])]
        for o in objs:
            n += 1
            best = max(((iou(box(o), b), lab) for b, lab in bb), default=(0.0, None))
            if best[0] >= 0.9:
                n9 += 1; same += best[1] == o["label"]
    nb = sum(len(v) for v in B.values())
    return f"原檔 {n} 個框、新檔 {nb} 個；IoU≥0.9 對得到 {n9 / n:.2%}，其中類別相同 {same / max(n9, 1):.2%}"


def upstream(w, log, then_chain):
    make_workdir(w)
    rows, bad = [], 0
    for name, cmd, out in UPSTREAM:
        if out and (w / out).exists() and EXP.get(out) and sha(w / out) == EXP[out]:
            print(f"（已做過、一致）{name}"); rows.append((name, out, EXP[out], EXP[out], "✅ 一致")); continue
        print(f"▶ {name}", flush=True)
        rc, dt = yolo_predict(w, log) if cmd == ["@yolo"] else run(cmd, w, log)
        if rc:
            print(f"  ✗ 失敗（exit {rc}），看 {log}"); rows.append((name, out or "—", "—", EXP.get(out, "—"), f"❌ exit {rc}")); bad += 1; break
        if out:
            ok = compare(w, out, rows, name, dt)
            bad += not ok
            if cmd == ["@yolo"] and not ok:
                # 不同 GPU／CPU 的浮點差會讓框有些微不同，後面每一步都會跟著變，就沒辦法逐步核對。
                # 所以記下差多少，再改用附上的原預測檔繼續，讓後面的步驟各自核對。
                re_ = w / out.replace(".json", "_rerun.json")
                shutil.move(w / out, re_)
                shutil.copy(ref_path(out), w / out)
                msg = pred_agreement(w / out, re_)
                print("  YOLO 預測和原檔不同：" + msg + "。後面改用附上的原預測檔繼續。", flush=True)
                rows.append(("（YOLO 差異）", out.replace(".json", "_rerun.json"), "—", "—", msg + "；後面改用原預測檔"))
        else:
            rows.append((name, "—", "—", "—", f"完成（{dt:.0f} 秒）"))
    v25 = "submissions/solar_v25_topk4.json"
    if then_chain and (w / v25).exists() and sha(w / v25) != EXP[v25]:
        # q 表和軌跡表是用 v25 的物件順序對應的；v25 不同時套上去會對錯框，所以不跑
        print("v25 和原檔不同，附的 q 表、軌跡表對不上位置，不接著跑 A 的鏈。")
        rows.append(("接 A 的鏈", "—", "—", "—", "略過（v25 不同）")); bad += 1
    elif then_chain and not any(r[4].startswith("❌") for r in rows):
        for k in KEEP:
            shutil.copy(ROOT / k, w / k)
        # A 的 v53 讀 p_dsup300／600（當初的檔名），內容就是 B 重做的名次 1–300、301–600
        shutil.copy(w / "results/p_dsupL_1_300.csv", w / "results/p_dsup300.csv")
        shutil.copy(w / "results/p_dsupL_301_600.csv", w / "results/p_dsup600.csv")
        print("接著用 B 重做的檔跑 A 的鏈（bag q、軌跡表沿用附上的檔）")
        r2, b2 = chain(w, log)
        rows += r2; bad += b2
    return rows, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["chain", "upstream", "train", "check"])
    ap.add_argument("file", nargs="?")
    ap.add_argument("--data", help="官方資料資料夾（專案裡沒有 data/ 時建立連結）")
    ap.add_argument("--then-chain", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args()
    os.chdir(ROOT)
    link_data(ROOT, a.data)
    if a.mode == "check":
        sys.exit(subprocess.run([PY, "data/author-kit_1012/make_submission.py", "--check", a.file], env=ENV).returncode)
    log = ROOT / f"repro_{a.mode}_log.txt"
    if a.mode == "chain":
        rows, bad = chain(ROOT, log)
    elif a.mode == "train":
        rows, bad = yolo_train(log, a.epochs, a.batch)
    else:
        rows, bad = upstream(ROOT / "work_up", log, a.then_chain)
    report(rows, ROOT / f"repro_{a.mode}_result.md")
    print(f"\n{'全部一致' if not bad else f'{bad} 步不一致或失敗'}；表格存在 repro_{a.mode}_result.md，細節在 {log.name}")


if __name__ == "__main__":
    main()
