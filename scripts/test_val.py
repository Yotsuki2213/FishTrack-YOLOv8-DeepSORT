import os
from pathlib import Path
from ultralytics import YOLO

os.chdir(Path(__file__).resolve().parent.parent)  # 工作目录切到项目根,保证相对路径稳定

if __name__ == '__main__':
    model = YOLO("./weights/100best.pt")

    # 添加更多输出信息
    results = model.val(
        data="./data/data.yaml",  # 替换为你的数据配置文件路径
        split="test",        # 明确指定评估test集（默认是val）
        save_json=False,     # 可选：保存评估结果为JSON文件（便于后续分析）
        plots=True,          # 必选：开启绘图（生成P/R/F1曲线等）
        project='./outputs/runs',  # 评估结果统一输出到 outputs/runs
    )
