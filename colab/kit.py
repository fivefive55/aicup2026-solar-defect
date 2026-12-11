"""Colab／Linux 用的 kit 替身（從 X06 的 linux_kit.py 複製）：介面和 5080 的 _kit/kit.py 一樣，讓 pack5080/job_seg.py 不用改就能跑。

- progress／say：印到 log（gpuq 會把輸出寫到 ~/ff/gpuq/logs/<id>.log）。
- setup_gpu：限制 PyTorch 顯示記憶體 90%；CUDA_VISIBLE_DEVICES 由 gpuq 設好。
- loader_workers：Linux 沒有 Windows 的 1455 問題，給 6 個 worker。
"""
import os
import sys
import time

_t0 = {}


def progress(done, total, msg=""):
    key = total
    _t0.setdefault(key, time.time())
    el = time.time() - _t0[key]
    eta = el / done * (total - done) if done else 0
    if done == total or done % 50 == 0:
        print(f"@@P {done}/{total} {msg} 已 {el / 60:.0f} 分，預估剩 {eta / 60:.0f} 分", flush=True)


def say(msg):
    print(f"@@M {msg}", flush=True)


def setup_gpu(frac=0.9):
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(frac)
        return torch.device("cuda")
    print("警告：沒有 CUDA", file=sys.stderr)
    return torch.device("cpu")


def nproc():
    return 4


def loader_workers(using_pool=False):
    return 0 if using_pool else int(os.environ.get("KIT_WORKERS", "6"))
