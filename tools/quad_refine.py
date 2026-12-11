"""Panel quad edge snapping 實驗：把每條邊沿法線平移，貼到影像梯度最強處。
用法：.venv\\Scripts\\python.exe -X utf8 tools\\quad_refine.py [outdir]
只評估 panel（OOF 5 folds），不改既有檔案。
"""
import csv, json, sys, time
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(1)
from scipy.ndimage import map_coordinates
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "tools"))
from evaluate import evaluate, load_gt, to_poly, iou, match_image
from postprocess import process

ROOT = PROJ / "data" / "9_16_train_set"


def order_ccw(q):
    q = np.array(q, float)
    c = q.mean(0)
    a = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    return q[np.argsort(a)]  # 影像座標(y向下)下為順時針，法線用質心判斷方向


def grads(img, sigma):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    return gx, gy


def line_inter(p1, d1, p2, d2):
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def refine(q, gx, gy, cfg):
    q = order_ccw(q)
    n = 4
    c = q.mean(0)
    H, W = gx.shape
    area0 = abs(cv2.contourArea(q.astype(np.float32)))
    L = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    short = min((L[0] + L[2]) / 2, (L[1] + L[3]) / 2)
    rng = cfg["rel"] * short if cfg["rel"] else cfg["abs"] * W / 640.0
    offs = np.arange(-rng, rng + 1e-6, cfg.get("step", 0.5) * (W / 640.0 if not cfg["rel"] else 1.0))
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        ln = np.linalg.norm(d)
        if ln < 1e-3:
            return q
        d = d / ln
        nrm = np.array([d[1], -d[0]])
        if np.dot(nrm, (a + b) / 2 - c) < 0:
            nrm = -nrm
        ts = np.linspace(0.1, 0.9, 25) * ln
        base = a[None] + ts[:, None] * d[None]
        sc = []
        for o in offs:
            pts = base + o * nrm
            x = np.clip(pts[:, 0], 0, W - 1); y = np.clip(pts[:, 1], 0, H - 1)
            gxs = map_coordinates(gx, [y, x], order=1); gys = map_coordinates(gy, [y, x], order=1)
            if cfg["grad"] == "mag":
                v = np.hypot(gxs, gys).mean()
            else:  # normal component, 取平均後絕對值（邊緣方向一致）
                v = abs((gxs * nrm[0] + gys * nrm[1]).mean())
            sc.append(v)
        sc = np.array(sc)
        i0 = int(np.argmin(np.abs(offs)))
        best = int(np.argmax(sc))
        s0 = sc[i0]
        if sc[best] > s0 * (1 + cfg["margin"]) + 1e-6 and best != i0:
            o = offs[best]
        else:
            o = 0.0
        lines.append((a + o * nrm, d))
    new = []
    for i in range(4):
        p = line_inter(lines[i - 1][0], lines[i - 1][1], lines[i][0], lines[i][1])
        if p is None:
            return q
        new.append(p)
    new = np.array(new)
    a1 = abs(cv2.contourArea(new.astype(np.float32)))
    if a1 < area0 * (1 - cfg["cap"]) or a1 > area0 * (1 + cfg["cap"]):
        return q
    if not to_poly(new.tolist()) or not to_poly(new.tolist()).is_valid:
        return q
    # 交點離原角點太遠 -> 不接受
    if np.max(np.linalg.norm(new - q, axis=1)) > rng * 3:
        return q
    return new


VARIANTS = {
    "A_abs4_normal_m10": dict(abs=4, rel=0, grad="normal", sigma=1.0, margin=0.10, cap=0.15),
    "B_rel4_normal_m10": dict(abs=0, rel=0.04, grad="normal", sigma=1.0, margin=0.10, cap=0.15),
    "C_abs4_mag_m10": dict(abs=4, rel=0, grad="mag", sigma=1.0, margin=0.10, cap=0.15),
    "D_rel4_normal_m30_s2": dict(abs=0, rel=0.04, grad="normal", sigma=2.0, margin=0.30, cap=0.15),
}


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"C:\Users\User\AppData\Local\Temp\claude\296f0979761e59a7\a641b1b8-faee-4411-ad36-9061dca192af\scratchpad")
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(PROJ / "data" / "folds.csv", encoding="utf-8")))
    groups = {r["frame_id"]: r["group"] for r in rows}
    predfiles = {"1": PROJ / "results/5080_f1/out/val_pred_f1.json"}
    for k in "2345":
        predfiles[k] = PROJ / f"results/5080_pack2/out/val_pred_f{k}.json"
    hedge = json.loads((PROJ / "reports" / "reasons_hedge.json").read_text(encoding="utf-8"))
    thr = {"solar_panel": 0.3, "hotspot": 0.2, "crack": 0.2}
    GT, PP = {}, {}
    for k, p in predfiles.items():
        frames = [r["frame_id"] for r in rows if r["fold"] == k]
        GT[k] = load_gt(ROOT, frames, groups)
        PP[k] = process(json.loads(p.read_text(encoding="utf-8")), thr, hedge, 0.5)
    # 只留 panel
    for k in PP:
        for key in PP[k]:
            PP[k][key] = [o for o in PP[k][key] if o["label"] == "solar_panel"]
    NEW = {v: {k: {} for k in PP} for v in VARIANTS}
    tsum = {v: 0.0 for v in VARIANTS}; nimg = 0
    for k in PP:
        for key, objs in PP[k].items():
            img = cv2.imdecode(np.fromfile(str(ROOT / key), np.uint8), cv2.IMREAD_COLOR)
            nimg += 1
            gcache = {}
            for v, cfg in VARIANTS.items():
                t0 = time.time()
                if cfg["sigma"] not in gcache:
                    gcache[cfg["sigma"]] = grads(img, cfg["sigma"])
                gx, gy = gcache[cfg["sigma"]]
                res = []
                for o in objs:
                    q = np.array(o["points"], float)
                    nq = refine(q, gx, gy, cfg) if len(q) == 4 else q
                    res.append({"label": "solar_panel", "points": np.asarray(nq).tolist()})
                NEW[v][k][key] = res
                tsum[v] += time.time() - t0
    print(f"images={nimg}")

    def stats(pp, folds, mod):
        p2, g2 = {}, {}
        for k in folds:
            for key in PP[k]:
                if mod and key.split("/")[1] != mod: continue
                p2[key] = pp[k][key]; g2[key] = GT[k][key]
        f = evaluate(p2, g2)["TIoU_solar_panel"]
        ious = []
        for key, gobjs in g2.items():
            gs = [g for (l, g, *_) in gobjs if l == "solar_panel"]
            ps = [to_poly(o["points"]) for o in p2.get(key, [])]
            for a, b in match_image(gs, ps):
                ious.append(iou(gs[a], ps[b]))
        return f, np.array(ious)

    lines = []
    base = {}
    for scope, folds in [("ALL", list("12345"))]:
        for mod in (None, "EO", "IR"):
            base[mod] = stats(PP, folds, mod)
    basef = {k: stats(PP, [k], None)[0] for k in "12345"}
    lines.append(f"baseline F1 all={base[None][0]:.4f} EO={base['EO'][0]:.4f} IR={base['IR'][0]:.4f} IoU med={np.median(base[None][1]):.4f} mean={base[None][1].mean():.4f}")
    lines.append("variant | F1 all | EO | IR | dF1 all/EO/IR | per-fold dF1 | IoU med before->after | mean | s/img")
    for v in VARIANTS:
        r = {mod: stats(NEW[v], list("12345"), mod) for mod in (None, "EO", "IR")}
        pf = {k: stats(NEW[v], [k], None)[0] - basef[k] for k in "12345"}
        lines.append(f"{v} | {r[None][0]:.4f} | {r['EO'][0]:.4f} | {r['IR'][0]:.4f} | "
                     f"{r[None][0]-base[None][0]:+.4f}/{r['EO'][0]-base['EO'][0]:+.4f}/{r['IR'][0]-base['IR'][0]:+.4f} | "
                     + " ".join(f"{pf[k]:+.4f}" for k in "12345") +
                     f" | {np.median(base[None][1]):.4f}->{np.median(r[None][1]):.4f} (EO {np.median(base['EO'][1]):.4f}->{np.median(r['EO'][1]):.4f}, IR {np.median(base['IR'][1]):.4f}->{np.median(r['IR'][1]):.4f})"
                     f" | mean {base[None][1].mean():.4f}->{r[None][1].mean():.4f} | {tsum[v]/nimg:.3f}")
    txt = "\n".join(lines)
    print(txt)
    (out / "quad_refine_result.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
