import os
from pathlib import Path
from ultralytics import YOLO

os.chdir(Path(__file__).resolve().parent.parent)  # 工作目录切到项目根,保证相对路径稳定

model = YOLO("weights/100best.pt")  # 加载模型
input = "./assets/images/miku1.png"
print(f"检测类别: {model.names}")
# 执行检测并保存结果(默认存到 runs/detect/predict)
model.predict(source=input, save=True, conf=0.5, project='./outputs/runs')
