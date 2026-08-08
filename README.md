# 🐟 FishTrack · 鱼类目标检测与跟踪系统（YOLOv8 + DeepSORT · 🚀 GPU 加速版）

> 面向水下场景的视觉工作台：**YOLOv8 检测 + DeepSORT 跟踪 + PySide6 桌面 GUI**,基于 CUDA 加速的实时推理。

![Python](https://img.shields.io/badge/Python-3.12-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2BCUDA%2012.1-ee4c2c.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange.svg)
![DeepSORT](https://img.shields.io/badge/DeepSORT-RealTime-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey.svg)

> 前身项目已迁移至归档: [Yolov8-Deepsort-fishdetected (CPU 版)](https://github.com/Yotsuki2213/Yolov8-Deepsort-fishdetected) —— **本仓库为 GPU 加速重制版,推荐使用**。

一个面向水下场景的视觉工作台：YOLOv8 做目标检测,DeepSORT 做多目标跟踪,配 PySide6 桌面 GUI,开箱即用。

![UI 预览](docs/screenshot.png)

本项目处于开发中，更多细节可以联系作者邮箱，希望对您有帮助！(如果可以点个star的话，瓦塔西什么都会做的~)

> 📖 推荐阅读：[Ultralytics YOLO 官方文档](https://docs.ultralytics.com/zh/)

---

## ✨ 项目特性

- 🚀 **GPU 加速推理** — CUDA 12.1 + cuDNN，单帧检测 25ms 以内（RTX 40 系）
- 🎯 **YOLOv8 检测** + **DeepSORT 跟踪** 双引擎，端到端流水线
- 🖥️ **PySide6 桌面 GUI**：视频 / 摄像头一键切换，原图 / 结果双画面对照，深色简约风
- 🎬 **多输入源支持**：本地视频 / 摄像头 / RTSP 实时流
- 📦 **完整训练闭环**：训练 / 超参调优 / 评估 / 推理 / 数据增强脚本齐备
- 🧰 **数据预处理工具集**：`tools/` 下含 XML→TXT 转换、自动标注、类别合并等十余个工具
- 🗂️ **规范目录结构**：训练产物、权重、数据集分离，可随项目整体迁移

### vs. CPU 版对比

| 项 | CPU 版（已归档） | GPU 版（本仓库） |
|------|------|------|
| 推理速度 | 200-500ms/帧 | **20-30ms/帧**（提升约 15-20×） |
| 训练时长 | 8-12 小时/100 epoch | **30-60 分钟/100 epoch** |
| 桌面 GUI | 无 | ✅ PySide6 深色简约界面 |
| 视频实时跟踪 | 卡顿 | ✅ 流畅 |
| 最低硬件 | 任意 CPU | NVIDIA 显卡（≥ 4GB 显存） |
- 🗂️ **规范目录结构**：训练产物、权重、数据集分离，可随项目整体迁移

---

## 📁 项目结构

```
Yolo-DeepSort-FishDetected/
├── README.md               # 本文档
├── requirements.txt        # Python 依赖
├── data/                   # 数据集（train/val/test 图像 + labels）
│   └── data.yaml           # 数据配置（已改为相对路径，可随项目移动）
├── weights/                # 模型权重
│   ├── 100best.pt          # 训练得到的权重
│   └── yolo11n.pt / yolov8n.pt   # 预训练权重
├── scripts/                # 功能脚本（统一以项目根为工作目录）
│   ├── app.py              # 桌面 GUI 应用（主入口）
│   ├── train.py            # 模型训练
│   ├── search_space.py     # 超参数自动调优
│   ├── test_val.py         # 验证集 / 测试集评估
│   ├── test_img.py         # 单张图片检测
│   ├── video_detect.py     # 视频检测（无跟踪）
│   ├── track_test.py       # 视频检测 + DeepSORT 跟踪（测试脚本）
│   ├── test_video.py       # RTSP 实时视频流检测
│   └── videocut.py         # 视频抽帧（数据采集）
├── tools/                  # 数据集预处理脚本（标注格式转换、数据清洗等）
├── assets/
│   ├── images/             # 测试图片
│   └── videos/             # 输入视频素材
├── outputs/                # 运行产物（训练结果、输出视频等，可再生成）
│   ├── runs/               # Ultralytics 训练 / 预测 / 评估结果
│   ├── videos/             # 检测 / 跟踪输出视频
│   └── video_cut/          # 视频抽帧结果
└── docs/                   # 文档配图（训练曲线、结果图表、UI 截图等）
```

> 所有 `scripts/` 脚本运行时会自动把工作目录切到项目根，相对路径从项目根解析，因此无论从哪个位置启动都能正常运行。
> `outputs/`、`weights/`、`data/` 均为生成物或大文件，已加入 `.gitignore`。

---

## 🚀 快速开始

### 硬件要求

- **GPU（必需）**：NVIDIA 显卡，≥ 4GB 显存（推荐 RTX 30/40 系）
- **CUDA**：12.1（驱动 ≥ 530）
- **内存**：≥ 8GB

### 1. 环境准备

推荐使用 conda（GPU 训练场景）或项目内 venv（轻量工具场景）：

```bash
# Conda（推荐，含 GPU 训练）
conda create -n fish-detect python=3.12
conda activate fish-detect
pip install -r requirements.txt

# PyTorch 需单独装 CUDA 版（清华镜像无 nvidia channel）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

> ⚠️ setuptools 必须 `<81`（83 版移除了 `pkg_resources`，部分老包会报错）：
> ```bash
> pip install "setuptools<81"
> ```

### 2. 启动 GUI

```bash
python scripts/app.py
```

打开后选择 **视频检测** 或 **摄像头检测**，加载视频即可开始。

### 3. 命令行检测 / 跟踪

| 场景 | 命令 |
|------|------|
| 桌面 GUI（视频 / 摄像头） | `python scripts/app.py` |
| 图片检测 | `python scripts/test_img.py` |
| 视频检测（无跟踪） | `python scripts/video_detect.py` |
| 视频检测 + 跟踪（测试） | `python scripts/track_test.py` |
| RTSP 实时流检测 | `python scripts/test_video.py`（需配合 ffmpeg 和 mediamtx） |

测试图片放 `assets/images/`，输入视频放 `assets/videos/`，输出视频在 `outputs/videos/`。

---

## 📚 数据集准备（重点）

鱼类识别的核心在于数据集质量。模型只能识别你"喂"给它的内容，例如：
- 如果训练集中没有深海鱼样本，模型就无法识别深海鱼；
- 如果背景复杂且缺乏多样性，模型容易误判背景为鱼类。

因此，优化数据集是提升模型性能的关键。

### 数据采集建议

1. **光照条件多样化**：包括水下昏暗、阳光直射、黄昏微光等场景。
2. **鱼的姿态全面**：包含正面、侧面、倾斜、游动等多种姿态。
3. **拍摄视角多样**：水平视角、俯视、仰视等角度全覆盖。
4. **水域环境丰富**：淡水、海水、养殖池、河流等不同环境。
5. **鱼类大小差异**：近景（大鱼）、中景（普通大小）、远景（小鱼）。
6. **遮挡场景补充**：模拟水草、岩石等遮挡情况。
7. **多鱼共存场景**：采集画面中出现多种鱼类的样本。

---

## 🏋️ 训练模型

### 数据准备

将鱼类图像和标签放入 `data` 目录：
- `train`：训练集
- `val`：验证集
- `test`：测试集

标签格式需符合 YOLO 要求，推荐使用 LabelImg 或 CVAT 标注工具。

### 数据配置

`data/data.yaml` 已改为相对路径（相对该文件所在目录解析），可直接使用：

```yaml
train: train/images
val: val/images
test: test/images
nc: 1  # 类别数量
names:
  - 'fish'
```

### 启动训练

```bash
python scripts/train.py
```

训练结果输出到 `outputs/runs/`，权重在 `outputs/runs/detect/train*/weights/best.pt`。

---

## 📊 评估模型

```bash
python scripts/test_val.py
```

### 核心指标

- **精确率 (Precision)**：预测为鱼的样本中，实际是鱼的比例。
- **召回率 (Recall)**：实际是鱼的样本中，被正确预测的比例。
- **mAP50**：IoU 阈值为 0.5 时的平均精度。
- **mAP50-95**：多个 IoU 阈值下的平均精度。

### 结果图表

- 混淆矩阵：显示预测与真实的匹配情况。
- F1 曲线：展示不同置信度下的 F1 分数。
- P/R 曲线：精确率与召回率随置信度变化的趋势。

---

## 🎯 优化建议

### 数据集优化

- 增加样本数量，覆盖更多鱼类种类和环境。
- 清洗低质量样本，修正标注错误（`tools/` 下有现成脚本）。
- 平衡各类别样本数量。

### 超参数调优

使用 `python scripts/search_space.py` 自动优化超参数。

### 模型结构优化

- 若部署在边缘设备，选择轻量级模型如 YOLOv8n。
- 使用迁移学习，基于公开数据集预训练模型进行微调。

---

## 🤝 致谢

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [DeepSORT](https://github.com/levan92/deep-sort-realtime)
- [PySide6](https://wiki.qt.io/Qt_for_Python)

---

## ⭐ Star

如果这个项目对您有帮助，欢迎点个 ⭐ 鼓励一下作者，您的支持是持续更新的动力！
