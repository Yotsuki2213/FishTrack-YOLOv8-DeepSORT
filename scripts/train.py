import os
from pathlib import Path
from ultralytics import YOLO
import torch

os.chdir(Path(__file__).resolve().parent.parent)  # 工作目录切到项目根,保证相对路径稳定
print(torch.__version__, torch.version.cuda)  # 输出当前 PyTorch 和 CUDA 版本

if __name__ == '__main__':
    model = YOLO('./outputs/runs/detect/train12/weights/last.pt')

    model.train(
       data='./data/data.yaml',
       epochs=100,
       imgsz=640,
        # device='0', # '0'表示GPU
        device='0',
        batch=8,
        cls=True, # 类别权重自动平衡
        project='./outputs/runs',  # 训练结果统一输出到 outputs/runs
    )
