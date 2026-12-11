# AI CUP 2026 太陽能板瑕疵檢測與根因分析：TEAM_11965 程式碼

最終提交檔：`submissions/solar_v106_trackdrop.json`（SHA256 前 12 碼 `1d59a56837cc`）。
Public 0.9041605（39/363）；Private 0.8326435（第 43 名）。

這份程式可以從官方資料和附上的 YOLO 權重，重現最終提交檔（逐位元相同，每一步都核對 SHA256）。

## 1. 環境與安裝
- Python 3.12（開發時用 3.13，結果相同）。Linux 或 Google Colab。
- 只跑核對鏈（A）只要 CPU；從權重重做上游（B）、重新訓練（C）要 NVIDIA GPU。

```bash
git clone https://github.com/fivefive55/aicup2026-solar-defect solar && cd solar
pip install -r colab/requirements_a.txt                      # A
pip install torch==2.15.0 torchvision==0.29.2                # B、C 另外要
pip install -r colab/requirements_b.txt
```

Colab：直接開 `colab/solar_repro.ipynb`，照格子順序執行（會自己 clone 這個 repo、用 uv 建 Python 3.12 環境）。

## 2. 資料放置
官方資料請從競賽頁下載，放在 repo 根目錄的 `data/`（或執行時用 `--data <資料夾>` 指定）：
```
data/9_16_train_set/train/EO/{image,json}/...     # 訓練集（官方）
data/9_16_train_set/train/IR/{image,json}/...
data/9_30_test_set/test/EO/image/*.jpg             # 測試集（官方）
data/9_30_test_set/test/IR/image/*.jpg
data/SolarDefectDataset_supplement/train_groups.csv   # 官方補充：案場分組（用來切 5 折）
data/author-kit_1012/make_submission.py            # 官方 evaluation kit（格式檢查）
```

## 3. 目錄與檔案說明
| 路徑 | 內容 |
|---|---|
| `tools/` | 全部原始程式：前處理、特徵、分類器訓練、推論、後處理（含開發期間的實驗程式；最終流程用到的列在第 4 節） |
| `pack5080/job_seg.py`、`seg_utils.py` | YOLO11m-seg 訓練與推論（Ultralytics） |
| `colab/repro.py` | 重現驅動程式：依序執行第 4 節的每一步並核對雜湊 |
| `colab/solar_repro.ipynb` | Colab notebook |
| `colab/expected.json` | 每個產物的原始 SHA256（前 12 碼） |
| `colab/requirements_*.txt` | 固定版本的套件清單 |
| `runs/seg_all100/last.pt` | **YOLO11m-seg 權重**（全部訓練資料、1280、100 epoch） |
| `results/x06_all100/args.yaml`、`results.csv` | YOLO 訓練參數與每個 epoch 的紀錄 |
| `results/x06_all100/out/test_pred_fall100.json` | 用上面權重推論測試集的原始預測 |
| `reports/reasons_hedge.json` | 根因文字（hotspot、crack 各一句，取自訓練集標註） |
| `results/*.csv` | 中間檔（見第 5 節） |
| `submissions/solar_v25_topk4.json` | 核對鏈 A 的起點 |
| `submissions/solar_v106_trackdrop.json` | 最終提交檔（重現的目標） |

## 4. 從訓練到產生提交檔的完整指令
以下都在 repo 根目錄執行。`python colab/repro.py <模式>` 會依序執行同樣的指令並核對結果；想逐步執行時照下表即可。

### 4.1 訓練（C，選做；約 4 小時，RTX 5080）
```bash
python tools/make_folds.py                 # data/folds.csv：依案場分組 5 折
python tools/to_yolo_seg.py                # data/yolo_seg/：labelme → YOLO-seg 格式
python colab/repro.py train                # YOLO11m-seg：yolo11m-seg.pt、imgsz 1280、100 epoch、batch 2、seed 0、patience 0
```
其餘模型（邏輯迴歸、DINOv2＋LR）訓練只要幾秒到幾分鐘，包含在 4.2 裡。

### 4.2 用已訓練的權重推論，產生最終提交檔（B；約 1 小時）
```bash
python colab/repro.py upstream --then-chain
```
等於依序執行：
```bash
python tools/make_folds.py
python pack5080/job_seg.py predict --fold all --name seg_all100 --imgsz 1280      # → test_pred_fall100.json（由 repro.py 搭好目錄後執行）
python tools/module_features.py
python tools/train_clean.py
python tools/train_scene.py
python tools/apply_hotspot.py --pred results/x06_all100/out/test_pred_fall100.json --model models/hotspot_sceneclean_all.pkl --pseudo-model models/hotspot_clean_all.pkl --thr 0.5 --out submissions/solar_v10_all100.json
python tools/self_train_test.py --src submissions/solar_v10_all100.json --out submissions/solar_v22_selftrain.json
python tools/self_train_test.py --src submissions/solar_v22_selftrain.json --topk 4 --out submissions/solar_v25_topk4.json
python tools/v25_rank.py
python tools/crack_score.py --weights runs/seg_all100/last.pt --name all100
python tools/add_crack.py --src submissions/solar_v25_topk4.json --th 0.1 --out submissions/solar_v47_final.json
python tools/pc_feats_dump.py
python tools/dino_sup.py embed-train
python tools/dino_sup.py embed-test
python tools/dino_sup.py fit
python tools/rank_layers.py --csv results/dsup_test.csv --col p --cuts 0 300 600 --prefix p_dsupL
python tools/rank_layers.py --csv results/dsup_test.csv --col p --cuts 0 600 --prefix p_dsupL
python tools/list_probe.py --A results/p_dsupL_1_300.csv --B results/p_dsupL_301_600.csv --out submissions/solar_v53_dsup.json
python tools/gray_rank.py --model models/hotspot_sceneclean_all.pkl
python tools/dsup_gray.py embed
python tools/dsup_gray.py fit
# 接 4.3 的核對鏈
```

### 4.3 核對鏈：v25 → v106（A；只要 CPU，約 35 分鐘）
```bash
python colab/repro.py chain
```
等於依序執行：
```bash
python tools/make_folds.py
python tools/add_crack.py --src submissions/solar_v25_topk4.json --th 0.1 --out submissions/solar_v47_final.json
python tools/list_probe.py --A results/p_dsup300.csv --B results/p_dsup600.csv --out submissions/solar_v53_dsup.json
python tools/list_probe.py --A results/p_dsupL_1_600.csv --out submissions/base_v69_noins.json
python tools/insure_gray.py --n 55 --base submissions/base_v69_noins.json --out submissions/solar_v69_prod600.json
python tools/insure_spread.py --n 0 --pc-drop-dsup-q 0.2 --pc-drop-v25-q 0.3 --pc-add-q 0.25 --q-file bag_test_qmax.csv --q-file-add bag_test_qmin.csv --out submissions/solar_v86_v84add152.json
python tools/crack_map.py --src submissions/solar_v86_v84add152.json --out submissions/solar_v97_v86drop.json --drop-other-gray
python tools/keep_ins.py --src submissions/solar_v97_v86drop.json --pos results/ins55_pos_solar_v86_v84add152.csv --out submissions/solar_v98_v97ins.json
python tools/track_fill.py --src submissions/solar_v98_v97ins.json --out submissions/solar_v106_trackdrop.json --drop-below 0.25 --min-n 5
python colab/repro.py check submissions/solar_v106_trackdrop.json     # 官方格式檢查
```

## 5. 附上、不重新產生的中間檔
| 檔案 | 產生方式 | 為什麼附上 |
|---|---|---|
| `results/bag_test_qmax.csv`、`bag_test_qmin.csv` | `tools/bag_fuse.py`、`tools/bag_cons.py` | 擬合時用了 Public 分層量測到的命中比例當弱監督（寫死在 `bag_fuse.py`），還需要開發期間的多份探針提交檔當輸入 |
| `results/pc2_track.csv` | `tools/xreg.py --target pcself`，再 `tools/gg_tracks2.py --pairs results/xreg_pcself.csv --sub submissions/solar_v25_topk4.json --tag pc2` | ORB＋RANSAC 在多程序下沒有固定亂數，重跑配對數可能略有不同 |
| 其餘 `results/*.csv` | 4.2 會重新產生並和附上的比對 | 讓 4.3 可以單獨執行 |

## 6. 預期輸出與差異範圍
- `submissions/solar_v106_trackdrop.json`：SHA256 前 12 碼 `1d59a56837cc`，1,392 張影像、63,630 個物件（solar_panel 62,297、hotspot 1,272、crack 61）。
- 每段執行完會產生 `repro_<模式>_result.md`（每一步的雜湊和原檔比較）和 `repro_<模式>_log.txt`。
- 實測（Linux、Python 3.12）：
  - A：9 個產物全部逐位元一致。
  - B：YOLO 推論在不同 GPU／torch 版本下有極小差異（64,456 個框中 99.99% 以 IoU ≥ 0.9 對到、類別 99.78% 相同），`repro.py` 會報告差異並改用附上的原預測檔繼續；之後 v10、v22、v25、v47、v53 到 v106 全部逐位元一致。中間 csv 只有浮點差（最大約 1e-3）。
  - 完全用重新推論的框往下做時，最終檔會略有不同（實測 hotspot 1,267 片，原 1,272 片）。
  - C：在同一台機器重訓兩次，測試預測檔逐位元相同；換 GPU 可能有小差異。

## 7. 硬體與執行時間
| 項目 | 硬體 | 時間 |
|---|---|---|
| YOLO11m-seg 訓練 | RTX 5080 16 GB、i9-7980XE、128 GB RAM | 14,893 秒（約 4.1 小時） |
| YOLO 推論 1,392 張 | 同上 | 128 秒 |
| 4.2 全部 | 同上 | 約 1 小時 |
| 4.3 核對鏈 | CPU | 約 35 分鐘（兩次遮罩修框各約 16 分鐘） |

## 8. 授權
本 repo 以 GNU AGPL-3.0 授權（見 `LICENSE`），與所使用的 Ultralytics YOLO（AGPL-3.0）相容。DINOv2（`facebook/dinov2-small`）為 Apache-2.0。官方資料集不包含在本 repo，使用條件依主辦單位規定。
