"""報告貳.1 的圖 1（推論流程）與圖 2（訓練流程）。  python tools/report_flow.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

plt.rcParams["font.family"] = ["Microsoft JhengHei", "DFKai-SB", "sans-serif"]
OUT = Path(__file__).resolve().parent.parent / "reports" / "figs"
C = {"data": "#e3f2fd", "model": "#fff3e0", "post": "#e8f5e9", "out": "#f3e5f5", "public": "#ffebee"}


def box(ax, x, y, w, h, text, kind, fs=9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=C[kind], ec="#455a64", lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x0, y0, x1, y1, label="", dx=0.08, dy=0.0, fs=7.5):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#37474f", lw=1.0))
    if label:
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, label, fontsize=fs, color="#263238", ha="left", va="center")


def legend(ax, x, y):
    items = [("data", "資料"), ("model", "模型／學習"), ("post", "後處理（規則）"), ("public", "用到 Public 分層比例"), ("out", "輸出")]
    for i, (k, t) in enumerate(items):
        ax.add_patch(FancyBboxPatch((x + i * 2.05, y), 0.35, 0.22, boxstyle="round,pad=0.01", fc=C[k], ec="#455a64", lw=0.8))
        ax.text(x + i * 2.05 + 0.45, y + 0.11, t, fontsize=8, va="center")


def fig1():
    fig, ax = plt.subplots(figsize=(11, 13.5))
    ax.set_xlim(0, 11); ax.set_ylim(0, 13.5); ax.axis("off")
    box(ax, 2.6, 12.8, 3.6, 0.6, "EO 測試影像（1920×1080）", "data")
    box(ax, 8.2, 12.8, 3.8, 0.6, "IR 測試影像（640×512）", "data")
    box(ax, 8.2, 11.6, 3.8, 0.7, "偽彩色判斷：非黑區 |R−B| 平均 > 8\n是 → BT.601 轉灰階", "post")
    arrow(ax, 8.2, 12.5, 8.2, 11.95)
    box(ax, 5.4, 10.2, 6.0, 0.8, "YOLO11m-seg（1280，conf 0.05）\n遮罩 → 凸包＋Douglas–Peucker 四邊形", "model")
    arrow(ax, 2.6, 12.5, 4.0, 10.6, "EO 影像")
    arrow(ax, 8.2, 11.25, 6.8, 10.6, "IR（灰階）")
    box(ax, 2.6, 8.7, 4.2, 0.8, "EO：solar_panel／crack\n＋crack 機率 ≥ 0.1 補標", "post")
    box(ax, 8.2, 8.7, 4.2, 0.8, "IR：所有框視為模組\n相對熱度特徵（中位數／MAD）", "post")
    arrow(ax, 4.2, 9.8, 3.0, 9.1, "EO 四邊形＋類別＋crack 機率", dx=-2.6, dy=0.15)
    arrow(ax, 6.6, 9.8, 7.8, 9.1, "IR 四邊形", dx=0.15)
    box(ax, 6.6, 7.2, 2.9, 0.9, "灰階 IR：\nsceneclean LR\np ≥ 0.5", "model")
    box(ax, 9.6, 7.2, 2.6, 0.9, "偽彩色 IR：\nclean LR → 自我訓練\n取前 4%", "model")
    arrow(ax, 7.6, 8.3, 6.8, 7.65, "特徵")
    arrow(ax, 8.8, 8.3, 9.4, 7.65, "特徵")
    box(ax, 9.6, 5.7, 2.6, 0.9, "DINOv2-small＋LR（dsup）\n前 600 改標 hotspot", "model")
    arrow(ax, 9.6, 6.75, 9.6, 6.15, "v25 熱點名單", dx=0.1)
    box(ax, 9.6, 4.2, 2.6, 0.9, "q 模型（袋子比例）\n刪 q_max 低、加 q_min 高", "public")
    arrow(ax, 9.6, 5.25, 9.6, 4.65, "6 個分數", dx=0.1)
    box(ax, 6.6, 5.7, 2.9, 0.9, "dsup-灰階\n保險片 55（每張 ≤ 2）", "model")
    arrow(ax, 6.6, 6.75, 6.6, 6.15, "灰階熱點", dx=0.1)
    box(ax, 6.6, 4.2, 2.9, 0.9, "裂紋對位（EO crack → IR）\n對不上的灰階熱點改回 panel", "post")
    arrow(ax, 6.6, 5.25, 6.6, 4.65)
    arrow(ax, 2.6, 8.3, 5.2, 4.4, "EO crack 位置", dx=-1.9, dy=-0.4)
    box(ax, 5.4, 2.7, 7.6, 0.8, "遮罩修框（非黑像素重擬四邊形，非黑比例 < 0.3 刪框）", "post")
    box(ax, 9.6, 1.6, 2.6, 0.7, "跨影格軌跡\nn ≥ 5、f < 0.25 → 刪熱點", "post")
    arrow(ax, 9.6, 3.75, 9.6, 1.95, "偽彩色熱點", dx=0.1)
    arrow(ax, 6.6, 3.75, 6.0, 3.1)
    arrow(ax, 2.6, 8.3, 2.6, 3.1, "EO 框與類別", dx=-1.3, dy=-1.6)
    box(ax, 4.0, 1.0, 5.0, 0.8, "根因文字：每類一句固定句\n→ submission.json", "out")
    arrow(ax, 5.4, 2.3, 4.6, 1.4, "四邊形＋類別")
    arrow(ax, 8.3, 1.6, 6.5, 1.1, "最終偽彩色熱點")
    legend(ax, 0.4, 0.05)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_infer.png", dpi=170)


def fig2():
    fig, ax = plt.subplots(figsize=(11, 8.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 8.6); ax.axis("off")
    box(ax, 5.5, 8.0, 7.0, 0.6, "訓練集：1,046 影格 × EO／IR（12 個案場群組，依群組切 5 折）", "data")
    box(ax, 1.9, 6.5, 3.3, 1.0, "YOLO11m-seg 微調\nCOCO 預訓練、全部 2,092 張\n100 epoch、AdamW、AMP", "model")
    box(ax, 5.5, 6.5, 3.3, 1.0, "IR 模組相對熱度特徵\n（GT 四邊形）", "post")
    box(ax, 9.1, 6.5, 3.3, 1.0, "灰階 IR 拉伸 p2–p98\n→ ironbow 上色\n→ 模組裁切 224×112", "post")
    arrow(ax, 3.5, 7.7, 2.2, 7.0, "影像＋多邊形標註", dx=-2.3)
    arrow(ax, 5.5, 7.7, 5.5, 7.0)
    arrow(ax, 7.5, 7.7, 8.8, 7.0)
    box(ax, 1.9, 4.6, 3.3, 0.8, "last.pt（固定最後一輪）", "out")
    arrow(ax, 1.9, 6.0, 1.9, 5.0)
    box(ax, 5.5, 4.9, 3.3, 0.9, "5 折折外機率\n找出 114 片可疑漏標", "model")
    arrow(ax, 5.5, 6.0, 5.5, 5.35, "特徵＋標籤", dx=0.1)
    box(ax, 5.5, 3.4, 3.3, 0.9, "移除可疑漏標後重訓 LR\nclean／sceneclean（C 0.3）", "model")
    arrow(ax, 5.5, 4.45, 5.5, 3.85)
    box(ax, 9.1, 4.9, 3.3, 0.9, "DINOv2-small（凍結）\nCLS＋patch 平均 − 同張中位數", "model")
    arrow(ax, 9.1, 6.0, 9.1, 5.35, "裁切影像", dx=0.1)
    box(ax, 9.1, 3.4, 3.3, 0.9, "dsup LR（C 0.001）\n折外 AUROC 0.978", "model")
    arrow(ax, 9.1, 4.45, 9.1, 3.85, "768 維", dx=0.1)
    box(ax, 4.0, 1.6, 4.6, 1.0, "測試時（無標註）：偽彩色自我訓練 LR\n種子 = 第一階段前 0.5% 熱點／後 70% 正常", "model")
    arrow(ax, 5.5, 2.95, 4.6, 2.1, "clean LR 分數", dx=0.15)
    box(ax, 8.8, 1.6, 3.6, 1.0, "q 模型：L-BFGS-B 擬合 7 參數\n目標 = Public 分層命中率 r_B", "public")
    arrow(ax, 9.1, 2.95, 9.0, 2.1, "dsup 分數", dx=0.1)
    arrow(ax, 6.3, 1.6, 7.0, 1.6)
    legend(ax, 0.4, 0.05)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_train.png", dpi=170)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    print("寫出", OUT / "fig1_infer.png", OUT / "fig2_train.png")
