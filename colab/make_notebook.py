"""產生 colab/solar_repro.ipynb（改 notebook 內容就改這支再跑一次）。  python colab/make_notebook.py"""
import json
from pathlib import Path

REPO = "https://github.com/fivefive55/aicup2026-solar-defect"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})


md(f"""
# AI CUP 2026 太陽能板瑕疵檢測與根因分析：重現 notebook（TEAM_11965）

最終提交檔：`solar_v106_trackdrop.json`（SHA256 前 12 碼 `1d59a56837cc`），Public 0.9041605、Private 0.8326435。程式碼：{REPO}

這份 notebook 分三段，每段都會把產生的檔和我們原本的檔逐一比對 SHA256：

| 段 | 做什麼 | 需要 | 時間（約） |
|---|---|---|---|
| **A（必跑）** | 從 v25 加上附的中間檔，依序產生 v47 → v69 → v86 → v97 → v98 → **v106** | CPU | 約 35 分鐘（兩次修框各約 16 分鐘） |
| **B（選跑）** | 從附的 YOLO 權重和官方資料重做上游：YOLO 推論 → 手工特徵 LR → v10 → v22 → v25 → 裂紋 → v47；DINOv2 特徵 → 名單 → v53。接著用重做的檔再跑一次 A 到 v106 | GPU（T4 即可） | 1–2 小時 |
| **C（選跑）** | 從 Ultralytics 預訓練權重重新訓練 YOLO11m-seg（1280、100 epoch），再推論和原預測檔比對 | GPU（A100／L4 建議） | 數小時 |

## 準備
程式碼和權重會從 GitHub 自動下載。只需要把官方資料放到 Google 雲端硬碟，例如 `MyDrive/solar/data/`，結構如下（就是官方壓縮檔解開的樣子）：
```
MyDrive/solar/data/9_16_train_set/train/{{EO,IR}}/...
MyDrive/solar/data/9_30_test_set/test/{{EO,IR}}/image/*.jpg
MyDrive/solar/data/SolarDefectDataset_supplement/train_groups.csv
MyDrive/solar/data/author-kit_1012/make_submission.py
```
放在別的地方時，改下一格的 `DRIVE_DIR`。
""")

code(f"""
DRIVE_DIR = "/content/drive/MyDrive/solar"   # 放 data/ 的資料夾
DATA = f"{{DRIVE_DIR}}/data"
REPO = "{REPO}"
WORK = "/content/solar"                       # 程式放這裡（全英文路徑）

from google.colab import drive
drive.mount("/content/drive")
""")

md("""## 0. 下載程式、建立固定版本的 Python 環境
用 `uv` 另外建一個 Python 3.12 虛擬環境，套件版本照我們產生提交檔時的環境固定，不動 Colab 本身的套件（不需要重新啟動執行階段）。資料會複製到本機磁碟（比直接讀雲端硬碟快很多）。""")

code("""
import os, subprocess
!rm -rf {WORK} && git clone -q --depth 1 {REPO} {WORK}
!mkdir -p {WORK}/data && cp -r {DATA}/9_16_train_set {DATA}/9_30_test_set {DATA}/SolarDefectDataset_supplement {DATA}/author-kit_1012 {WORK}/data/
!pip -q install uv
!uv venv -q --python 3.12 /content/venv
!VIRTUAL_ENV=/content/venv uv pip install -q -r {WORK}/colab/requirements_a.txt
os.chdir(WORK)
PY = "/content/venv/bin/python"
!{PY} --version && ls {WORK}
""")

md("""## A. v25 → v106 核對鏈（必跑）
每一步只改標籤，框座標全程和 v25 相同。輸出表格最後一欄全部是「✅ 一致」就代表提交檔重現成功。""")

code("""
!{PY} colab/repro.py chain
from IPython.display import Markdown, display
display(Markdown(open("repro_chain_result.md", encoding="utf-8").read()))
""")

code("""
# 用官方 kit 檢查提交檔格式
!{PY} colab/repro.py check submissions/solar_v106_trackdrop.json
!sha256sum submissions/solar_v106_trackdrop.json
""")

md("""## B. 從權重重做上游（選跑，請先切換到 GPU 執行階段）
在 `work_up/` 裡從空的 results／submissions／models 開始做，不會動到 A 的檔。
- 需要下載：PyTorch 2.15.0（PyPI 預設的 CUDA 版）、`facebook/dinov2-small`（HuggingFace，約 88 MB；我們用的是 revision `ed25f3a3`）。
- 只有兩類中間檔沿用附的檔、不重做（理由見 `colab/README.md`）：偽彩色加減用的 q 表 `bag_test_qmax/qmin.csv`（用 Public 分層量測當弱監督擬合）、跨影格軌跡表 `pc2_track.csv`（ORB＋RANSAC 多程序、沒有固定亂數）。
- YOLO 推論在不同 GPU 上可能有極小的浮點差，框一動後面每一步都會變。所以推論結果和原檔不同時，表格會列出兩份預測的框有多一致，然後**改用附上的原預測檔繼續**，讓後面每一步（特徵、LR、自我訓練、DINOv2）各自核對。
- 只有重做出的 v25 和原檔一致時才接著跑 A 的鏈（q 表和軌跡表是照 v25 的物件順序對應的）。""")

code("""
!VIRTUAL_ENV=/content/venv uv pip install -q torch==2.15.0 torchvision==0.29.2   # PyPI 預設的 CUDA 版（cu132）
!VIRTUAL_ENV=/content/venv uv pip install -q -r colab/requirements_b.txt
!{PY} -c "import torch; print(torch.__version__, torch.cuda.is_available())"
""")

code("""
!{PY} colab/repro.py upstream --then-chain
display(Markdown(open("repro_upstream_result.md", encoding="utf-8").read()))
""")

md("""## C. 從頭訓練 YOLO11m-seg（選跑，需要數小時）
參數：`yolo11m-seg.pt` 預訓練權重、全部訓練資料、imgsz 1280、100 epoch、batch 2、seed 0、patience 0（不提早停止）。
原本在 RTX 5080 16 GB 上訓練；同一台機器重訓兩次，測試集預測檔 SHA256 完全相同（11/25 核對）。換成不同 GPU 時預測可能有小差異。
中斷後再執行同一格會從 `last.pt` 接著訓練。""")

code("""
RUN_TRAIN = False   # 要訓練就改成 True
if RUN_TRAIN:
    !{PY} colab/repro.py train
    display(Markdown(open("repro_train_result.md", encoding="utf-8").read()))
""")

md("""## 下載結果
把核對表、執行紀錄和重現出的提交檔打包下載。""")

code("""
!zip -q -j repro_outputs.zip repro_*_result.md repro_*_log.txt submissions/solar_v106_trackdrop.json
from google.colab import files
files.download("repro_outputs.zip")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).resolve().parent / "solar_repro.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("寫好", out)
