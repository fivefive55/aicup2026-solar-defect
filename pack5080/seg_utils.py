"""5080 包和本機共用的小工具：遮罩多邊形轉四邊形、IR 偽彩色轉灰階。"""
import cv2
import numpy as np
from PIL import Image


def min_rect(pts):
    return cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32))).tolist()


def quad(pts):
    """凸包上用二分搜尋 epsilon，讓 approxPolyDP 剛好收斂到 4 點；收斂不到就退回旋轉矩形（E1：四邊形幾乎沒有損失）。"""
    pts = np.asarray(pts, dtype=np.float32)
    h = cv2.convexHull(pts)
    if len(h) <= 4:
        return h.reshape(-1, 2).tolist()
    peri = cv2.arcLength(h, True)
    lo, hi = 0.0, 0.2 * peri
    for _ in range(40):
        mid = (lo + hi) / 2
        if len(cv2.approxPolyDP(h, mid, True)) > 4:
            lo = mid
        else:
            hi = mid
    a = cv2.approxPolyDP(h, hi, True)
    return a.reshape(-1, 2).tolist() if len(a) == 4 else min_rect(pts)


def is_pseudo_color(rgb, thr=8.0):
    """非黑區域的 |R-B| 平均 > thr 就當成偽彩色（訓練 IR 全是灰階：0/1046 張超過）。"""
    a = rgb.astype(np.int16)
    m = a.max(axis=2) > 10
    if not m.any():
        return False
    return float(np.abs(a[..., 0] - a[..., 2])[m].mean()) > thr


KEEP_COLOR = False   # E36：模型用彩色偽彩色訓練時設 True，偽彩色測試影像直接用彩色推論


def load_for_model(path, modality):
    """讀圖（PIL，避免 cv2 讀不了中文路徑），回傳 Ultralytics 要的 BGR numpy。

    IR 的偽彩色圖由程式自動判斷、一律用 BT.601 亮度轉灰階（和官方 baseline 相同）；不針對個別影像做人工處理。
    回傳 (bgr, 是否轉過灰階)。
    """
    rgb = np.asarray(Image.open(path).convert("RGB"))
    converted = False
    if modality == "IR" and not KEEP_COLOR and is_pseudo_color(rgb):
        y = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).round().clip(0, 255).astype(np.uint8)
        rgb = np.stack([y, y, y], axis=2)
        converted = True
    return np.ascontiguousarray(rgb[..., ::-1]), converted
