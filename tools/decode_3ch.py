"""三通道探針反推（Fable 11/24 公式，記在 reports/實驗紀錄.md）：從 v25 和探針的 hotspot／panel／crack 分數算
A 組（改標 hotspot）命中數、crack 新增命中數或 crack P/R/Gc（複製法）、B 組（只刪 panel 框）命中率。
數量都是「全測試等量」的 TIoU 加權值，看方向和大小，不是精確片數。
  python tools/decode_3ch.py --base 0.45600 0.92100 0.95200 --new <h> <p> <c> --nA 330 --nB 80 --nC 9
  python tools/decode_3ch.py --base ... --new ... --nA 100 --nB 200 --crack-dup 52
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--base", nargs=3, type=float, required=True, metavar=("H", "P", "C"), help="v25 的 hotspot panel crack（5 位小數）")
ap.add_argument("--new", nargs=3, type=float, required=True, metavar=("H", "P", "C"))
ap.add_argument("--nA", type=int, required=True)
ap.add_argument("--nB", type=int, required=True)
ap.add_argument("--nC", type=int, default=0, help="改標 crack 的片數")
ap.add_argument("--crack-dup", type=int, default=0, help="複製法：複製了幾個 crack 框（v25 是 52）")
ap.add_argument("--Nh", type=int, default=813, help="v25 hotspot 預測數")
ap.add_argument("--Gh", type=float, nargs="+", default=[1100, 1290], help="測試真熱點數（範圍）")
ap.add_argument("--Nc", type=int, default=52)
ap.add_argument("--Gc", type=float, nargs="+", default=[47, 52, 57])
ap.add_argument("--M", type=float, nargs="+", default=[118000, 126000], help="panel 預測數＋真 panel 數")
ap.add_argument("--b", type=float, nargs="+", default=[0.03, 0.06, 0.09], help="非熱點 panel 框原本就是誤報的比例")
a = ap.parse_args()
Fh, Fp, Fc = a.base
Gh_, Gp_, Gc_ = a.new
print(f"分數變化：hotspot {Gh_ - Fh:+.5f}  panel {Gp_ - Fp:+.5f}  crack {Gc_ - Fc:+.5f}")

# A 組：F=2TP/(N+G) → hA = (F'−F)(N+G)/2 + F'·nA/2
hAs = {}
for G in a.Gh:
    hA = (Gh_ - Fh) * (a.Nh + G) / 2 + Gh_ * a.nA / 2
    hAs[G] = hA
    print(f"A 組（Gh={G:.0f}）：命中約 {hA:.1f} / {a.nA} 片 → 命中率 {hA / a.nA:.3f}（損益點約 {Fh / 2:.3f}）")

# crack
hC = 0.0
if a.crack_dup:
    if abs(Gc_ - Fc) < 1e-4:
        print("crack 沒變 → 評分有去重，複製法不適用")
    else:
        P = 1 / (2 * (1 / Gc_ - 1 / Fc)); R = 1 / (2 * (2 / Fc - 1 / Gc_))
        print(f"crack 複製法：P {P:.3f}、R {R:.3f}、真 crack 約 {a.Nc * P / R:.1f} 片、命中約 {a.Nc * P:.1f}")
        print("  → P 高 R 低：缺口是漏抓（值得加 crack）；P 低：缺口是誤報（該刪 crack）")
elif a.nC:
    for G in a.Gc:
        S = a.Nc + G
        h = (Gc_ - Fc) * S / 2 + Gc_ * a.nC / 2
        print(f"crack 改標（Gc={G:.0f}）：命中約 {h:.1f} / {a.nC} 片")
    hC = (Gc_ - Fc) * (a.Nc + a.Gc[len(a.Gc) // 2]) / 2 + Gc_ * a.nC / 2

# panel：H = n(1 − F'p/2) − (Fp − F'p)·M/2 = 被拿掉的框裡原本是 panel 誤報的片數
nC_panel = 0 if a.crack_dup else a.nC
n = a.nA + a.nB + nC_panel
print(f"B 組（{a.nB} 片）命中率（列：M；欄：b={a.b}；A 組用 Gh={a.Gh[-1]:.0f}）：")
hA = hAs[a.Gh[-1]]
for M in a.M:
    H = n * (1 - Gp_ / 2) - (Fp - Gp_) * M / 2
    row = []
    for b in a.b:
        fpB = H - (hA + b * (a.nA - hA)) - (hC + b * (nC_panel - hC))
        row.append((fpB / a.nB - b) / (1 - b))
    print(f"  M={M:.0f}：拿掉的框裡誤報約 {H:.1f} 片 → " + "  ".join(f"{r:+.3f}" for r in row))
print("B 組命中率 ≥0.30 → 這一層值得加進成品（Fable 建議門檻；0.23–0.30 不採用）")
