"""讓 torchvision 和 cu128 版 torch 相配（11/18 第一次在 5080 跑時失敗：torchvision::nms does not exist）。

原因：舊版 kit 只從 cu128 來源裝 torch；torchvision 是 ultralytics 順帶從一般來源裝的，版本對不上。
（11/19 起 kit 的 run.ps1 已經會把兩個一起裝；這一步留著當保險，相配時什麼都不做。）
做法：torchvision 已經能在 GPU 上跑 nms 就結束；不能的話，從 cu128 來源把 torch 和 torchvision
一起重裝（--no-deps；同一個來源的最新版彼此相配）。
"""
import subprocess
import sys

import kit

INDEX = "https://download.pytorch.org/whl/cu128"
CHECK = ("import torch, torchvision; b = torch.rand(8, 4, device='cuda'); b[:, 2:] += b[:, :2]; "
         "torchvision.ops.nms(b, torch.rand(8, device='cuda'), 0.5); "
         "print(torch.__version__, torchvision.__version__)")


def check():
    r = subprocess.run([sys.executable, "-c", CHECK], capture_output=True, text=True)
    print(r.stdout, r.stderr[-2000:], flush=True)
    return r.returncode == 0, r.stdout.strip()


ok, ver = check()
if ok:
    kit.say(f"torch／torchvision 相配：{ver}")
    sys.exit(0)

kit.say("torchvision 和 torch 不相配，從 cu128 來源一起重裝")
cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--force-reinstall", "--no-deps",
       "torch", "torchvision", "--index-url", INDEX]
print(" ".join(cmd), flush=True)
subprocess.run(cmd)
ok, ver = check()
if not ok:
    kit.say("torchvision 還是不能用，請把失敗紀錄傳回來")
    sys.exit(1)
kit.say(f"torch／torchvision 相配：{ver}")
