import sys
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent.parent)  # 工作目录切到项目根,保证相对路径稳定

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QSplitter, QTextEdit, QFileDialog,
    QMessageBox, QStackedWidget, QGroupBox, QInputDialog,
)
from PySide6.QtCore import Qt, QTimer, Signal, Slot, QThread
from PySide6.QtGui import QImage, QPixmap

import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ---------------------------------------------------------------------------
# 主题:深色简约风,单一强调色(蓝),卡片式布局
# ---------------------------------------------------------------------------
APP_QSS = """
* {
    font-family: "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif;
    font-size: 13px;
}
QMainWindow, QWidget#AppRoot { background: #0e1116; }
QLabel { color: #e6e9ef; background: transparent; }

/* ---- 主菜单标题 ---- */
QLabel#HeroTitle { font-size: 28px; font-weight: 300; color: #ffffff; }
QLabel#HeroSub   { font-size: 13px; color: #8b94a7; }

/* ---- 功能卡片 ---- */
QFrame#FeatureCard {
    background: #161a22;
    border: 1px solid #232936;
    border-radius: 14px;
}
QFrame#FeatureCard[hover="true"] { background: #1b212b; border-color: #39445a; }
QFrame#FeatureCard[danger="true"] { border-color: #3a2626; }
QFrame#FeatureCard[danger="true"][hover="true"] { background: #221a1c; border-color: #f87171; }
QLabel#CardIcon  { font-size: 22px; }
QLabel#CardTitle { font-size: 15px; font-weight: 600; color: #e6e9ef; }
QLabel#CardDesc  { font-size: 12px; color: #8b94a7; }

/* ---- 按钮 ---- */
QPushButton {
    background: #4f8cff; color: #ffffff;
    border: none; border-radius: 9px;
    padding: 9px 22px; font-size: 13px; font-weight: 600;
}
QPushButton:hover    { background: #6ba0ff; }
QPushButton:pressed  { background: #3d74d8; }
QPushButton:disabled { background: #242a36; color: #5c6470; }
QPushButton#Ghost {
    background: transparent; color: #c9d0dd;
    border: 1px solid #2a3140;
}
QPushButton#Ghost:hover   { background: #1a2028; border-color: #3a4354; }
QPushButton#Ghost:pressed { background: #202631; }

/* ---- 卡片式分组 ---- */
QGroupBox {
    background: #161a22;
    border: 1px solid #232936; border-radius: 12px;
    margin-top: 14px; padding-top: 10px;
    font-size: 12px; font-weight: 600; color: #aeb6c4;
}
QGroupBox::title {
    subcontrol-origin: margin; left: 14px; top: 1px;
    padding: 0 6px;
}
QLabel#Canvas { background: #0a0d12; border: 1px solid #1e242e; border-radius: 8px; }
QLabel#CountValue { font-size: 42px; font-weight: 700; color: #34d399; }

/* ---- 信息文本区 ---- */
QTextEdit {
    background: #12161d; color: #b9c1cf;
    border: 1px solid #232936; border-radius: 10px;
    padding: 8px;
    font-family: "Cascadia Mono", "Consolas", monospace; font-size: 12px;
}
QTextEdit:focus { border-color: #4f8cff; }

/* ---- 分割条 / 滚动条 ---- */
QSplitter::handle { background: transparent; }
QSplitter::handle:horizontal { width: 12px; }
QScrollBar:vertical {
    background: transparent; width: 8px; margin: 0;
}
QScrollBar::handle:vertical { background: #2a3140; border-radius: 4px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #3a4354; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
"""


class FeatureCard(QFrame):
    """主菜单功能卡片:图标 + 标题 + 描述,整体可点击"""
    clicked = Signal()

    def __init__(self, icon, title, desc, danger=False, parent=None):
        super().__init__(parent)
        self.setObjectName("FeatureCard")
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(76)
        if danger:
            self.setProperty("danger", True)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(22, 14, 22, 14)
        lay.setSpacing(18)

        icon_lbl = QLabel(icon)
        icon_lbl.setObjectName("CardIcon")
        icon_lbl.setAlignment(Qt.AlignCenter)

        text_box = QVBoxLayout()
        text_box.setSpacing(3)
        title_lbl = QLabel(title)
        title_lbl.setObjectName("CardTitle")
        desc_lbl = QLabel(desc)
        desc_lbl.setObjectName("CardDesc")
        desc_lbl.setWordWrap(True)
        text_box.addWidget(title_lbl)
        text_box.addWidget(desc_lbl)

        lay.addWidget(icon_lbl)
        lay.addLayout(text_box)
        lay.addStretch()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def enterEvent(self, event):
        self.setProperty("hover", True)
        self._repolish()

    def leaveEvent(self, event):
        self.setProperty("hover", False)
        self._repolish()

    def _repolish(self):
        style = self.style()
        style.unpolish(self)
        style.polish(self)


class DetectionThread(QThread):
    """检测与跟踪线程"""
    frame_signal = Signal(np.ndarray, np.ndarray, list, int)
    finished_signal = Signal()

    def __init__(self, video_path=None, camera_id=0, mode='video'):
        super().__init__()
        self.video_path = video_path
        self.camera_id = camera_id
        self.mode = mode  # 'video' or 'camera'
        self.running = False
        self.paused = False

        # 加载模型
        model_path = "./weights/100best.pt"
        self.model = YOLO(model_path)

        # 初始化跟踪器
        self.tracker = DeepSort(
            max_age=15,
            nn_budget=100,
            n_init=3,
            max_cosine_distance=0.3
        )

        self.track_history = {}
        self.max_trajectory_length = 30

    def run(self):
        self.running = True
        self.paused = False

        if self.mode == 'video':
            cap = cv2.VideoCapture(self.video_path)
        else:
            cap = cv2.VideoCapture(self.camera_id)

        if not cap.isOpened():
            QMessageBox.critical(None, "错误", f"无法打开{'视频文件' if self.mode == 'video' else '摄像头'}")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS)) if self.mode == 'video' else 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.mode == 'video' else 0

        frame_count = 0

        while self.running and cap.isOpened():
            if self.paused:
                self.msleep(100)
                continue

            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            original_frame = frame.copy()

            # YOLO检测
            results = self.model(source=frame, conf=0.4, verbose=False)

            detections = []
            detected_objects = []

            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                scores = results[0].boxes.conf.cpu().numpy()
                class_ids = results[0].boxes.cls.cpu().numpy() if results[0].boxes.cls is not None else None
                names = self.model.names

                for i, (box, score, cls_id) in enumerate(zip(boxes, scores, class_ids)):
                    x1, y1, x2, y2 = map(int, box[:4])
                    w, h = x2 - x1, y2 - y1
                    detections.append([[x1, y1, w, h], score])

                    obj_info = {
                        'bbox': [x1, y1, x2, y2],
                        'confidence': score,
                        'class_id': int(cls_id),
                        'class_name': names[int(cls_id)] if names else f"类别{int(cls_id)}"
                    }
                    detected_objects.append(obj_info)

            # DeepSORT跟踪
            tracks = self.tracker.update_tracks(detections, frame=frame)

            # 可视化
            for track in tracks:
                if not track.is_confirmed():
                    continue

                bbox = track.to_ltrb()
                center_x = int((bbox[0] + bbox[2]) / 2)
                center_y = int((bbox[1] + bbox[3]) / 2)
                track_id = track.track_id
                class_name = "Unknown"

                # 匹配检测框获取类别
                for det_obj in detected_objects:
                    det_bbox = det_obj['bbox']
                    track_bbox = [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])]

                    if (abs(det_bbox[0] - track_bbox[0]) < 20 and
                            abs(det_bbox[1] - track_bbox[1]) < 20 and
                            abs(det_bbox[2] - track_bbox[2]) < 20 and
                            abs(det_bbox[3] - track_bbox[3]) < 20):
                        class_name = det_obj['class_name']
                        break

                # 更新轨迹
                if track_id not in self.track_history:
                    self.track_history[track_id] = []
                self.track_history[track_id].append((center_x, center_y))

                if len(self.track_history[track_id]) > self.max_trajectory_length:
                    self.track_history[track_id].pop(0)

                # 绘制轨迹线
                if len(self.track_history[track_id]) > 1:
                    for j in range(1, len(self.track_history[track_id])):
                        pt1 = self.track_history[track_id][j - 1]
                        pt2 = self.track_history[track_id][j]
                        cv2.line(frame, pt1, pt2, (0, 255, 0), 2)

                # 绘制跟踪框和ID
                cv2.rectangle(frame, (int(bbox[0]), int(bbox[1])),
                              (int(bbox[2]), int(bbox[3])), (0, 255, 0), 2)
                cv2.putText(frame, f'{class_name} ID:{track_id}',
                            (int(bbox[0]), int(bbox[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # 发送帧数据
            self.frame_signal.emit(original_frame, frame, detected_objects, frame_count)

            # 控制帧率
            if self.mode == 'video' and fps > 0:
                self.msleep(max(1, int(1000 / fps)))
            else:
                self.msleep(30)

        cap.release()
        self.finished_signal.emit()

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def stop(self):
        self.running = False
        self.wait()


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("鱼类目标检测与跟踪系统")
        self.setGeometry(100, 100, 1440, 900)
        self.setMinimumSize(1200, 760)
        self.setStyleSheet(APP_QSS)

        root = QWidget()
        root.setObjectName("AppRoot")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)

        # 创建堆叠窗口
        self.stacked_widget = QStackedWidget()
        root_layout.addWidget(self.stacked_widget)
        self.setCentralWidget(root)

        # 创建各个页面
        self.main_page = MainPage(self)
        self.video_page = VideoDetectionPage(self)
        self.camera_page = CameraDetectionPage(self)

        self.stacked_widget.addWidget(self.main_page)
        self.stacked_widget.addWidget(self.video_page)
        self.stacked_widget.addWidget(self.camera_page)


class MainPage(QWidget):
    """主界面"""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window

        outer = QVBoxLayout()
        outer.addStretch()
        outer.setAlignment(Qt.AlignCenter)

        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignCenter)
        layout.setSpacing(12)

        # 标题区
        hero_title = QLabel("🐟 鱼类目标检测与跟踪")
        hero_title.setObjectName("HeroTitle")
        hero_title.setAlignment(Qt.AlignCenter)
        hero_sub = QLabel("YOLOv8 · DeepSORT · 实时视觉工作台")
        hero_sub.setObjectName("HeroSub")
        hero_sub.setAlignment(Qt.AlignCenter)
        layout.addWidget(hero_title)
        layout.addWidget(hero_sub)
        layout.addSpacing(30)

        # 功能卡片
        video_card = FeatureCard("📹", "视频检测", "导入视频文件,进行目标检测与轨迹跟踪")
        video_card.clicked.connect(self.go_to_video)
        camera_card = FeatureCard("📷", "摄像头检测", "连接摄像头,实时检测与跟踪")
        camera_card.clicked.connect(self.go_to_camera)
        exit_card = FeatureCard("🚪", "退出系统", "关闭当前会话", danger=True)
        exit_card.clicked.connect(self.exit_system)

        for card in (video_card, camera_card, exit_card):
            card.setFixedWidth(400)
            layout.addWidget(card)

        outer.addLayout(layout)
        outer.addStretch()
        self.setLayout(outer)

    def go_to_video(self):
        self.main_window.stacked_widget.setCurrentIndex(1)

    def go_to_camera(self):
        self.main_window.stacked_widget.setCurrentIndex(2)

    def exit_system(self):
        reply = QMessageBox.question(self, "确认退出",
                                     "确定要退出系统吗？",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            QApplication.quit()


class BaseDetectionPage(QWidget):
    """基础检测页面(视频和摄像头的父类)"""

    def __init__(self, main_window, mode='video'):
        super().__init__()
        self.main_window = main_window
        self.mode = mode
        self.detection_thread = None

        self.init_ui()

    def init_ui(self):
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 16, 20, 16)
        main_layout.setSpacing(14)

        # 顶部工具栏
        top_layout = QHBoxLayout()
        back_btn = QPushButton("← 返回")
        back_btn.setObjectName("Ghost")
        back_btn.setFixedSize(96, 36)
        back_btn.clicked.connect(self.go_back)
        page_title = QLabel("视频检测" if self.mode == 'video' else "摄像头检测")
        page_title.setObjectName("HeroTitle")
        page_title.setStyleSheet("font-size: 20px; font-weight: 500;")
        top_layout.addWidget(back_btn)
        top_layout.addSpacing(8)
        top_layout.addWidget(page_title)
        top_layout.addStretch()
        main_layout.addLayout(top_layout)

        # 主体区域:左侧视频 + 右侧信息
        content_splitter = QSplitter(Qt.Horizontal)

        # 左侧视频显示区
        video_container = QWidget()
        video_layout = QVBoxLayout()
        video_layout.setContentsMargins(0, 0, 0, 0)
        video_layout.setSpacing(14)

        original_group = QGroupBox("原始画面")
        original_layout = QVBoxLayout()
        original_layout.setContentsMargins(10, 16, 10, 10)
        self.original_label = QLabel()
        self.original_label.setObjectName("Canvas")
        self.original_label.setMinimumSize(620, 320)
        self.original_label.setAlignment(Qt.AlignCenter)
        original_layout.addWidget(self.original_label)
        original_group.setLayout(original_layout)

        result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout()
        result_layout.setContentsMargins(10, 16, 10, 10)
        self.result_label = QLabel()
        self.result_label.setObjectName("Canvas")
        self.result_label.setMinimumSize(620, 320)
        self.result_label.setAlignment(Qt.AlignCenter)
        result_layout.addWidget(self.result_label)
        result_group.setLayout(result_layout)

        video_layout.addWidget(original_group)
        video_layout.addWidget(result_group)
        video_container.setLayout(video_layout)

        # 右侧信息面板
        info_panel = QWidget()
        info_panel.setMaximumWidth(320)
        info_layout = QVBoxLayout()
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(14)

        count_group = QGroupBox("当前鱼类数量")
        count_layout = QVBoxLayout()
        count_layout.setContentsMargins(10, 18, 10, 18)
        self.count_label = QLabel("0")
        self.count_label.setObjectName("CountValue")
        self.count_label.setAlignment(Qt.AlignCenter)
        count_layout.addWidget(self.count_label)
        count_group.setLayout(count_layout)

        info_group = QGroupBox("目标 ID 与坐标")
        info_layout_detail = QVBoxLayout()
        info_layout_detail.setContentsMargins(10, 16, 10, 10)
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        info_layout_detail.addWidget(self.info_text)
        info_group.setLayout(info_layout_detail)

        info_layout.addWidget(count_group)
        info_layout.addWidget(info_group, 1)
        info_panel.setLayout(info_layout)

        content_splitter.addWidget(video_container)
        content_splitter.addWidget(info_panel)
        content_splitter.setStretchFactor(0, 1)
        content_splitter.setStretchFactor(1, 0)
        main_layout.addWidget(content_splitter, 1)

        # 底部控制栏
        control_layout = QHBoxLayout()
        self.select_btn = QPushButton("选择视频" if self.mode == 'video' else "选择摄像头")
        self.select_btn.setFixedHeight(40)
        self.select_btn.clicked.connect(self.select_source)

        self.init_btn = QPushButton("初始化")
        self.init_btn.setFixedHeight(40)
        self.init_btn.clicked.connect(self.initialize)
        self.init_btn.setEnabled(False)

        self.pause_btn = QPushButton("暂停")
        self.pause_btn.setObjectName("Ghost")
        self.pause_btn.setFixedHeight(40)
        self.pause_btn.clicked.connect(self.toggle_pause)
        self.pause_btn.setEnabled(False)

        control_layout.addWidget(self.select_btn)
        control_layout.addWidget(self.init_btn)
        control_layout.addWidget(self.pause_btn)
        control_layout.addStretch()
        main_layout.addLayout(control_layout)

        self.setLayout(main_layout)

        # 状态变量
        self.source_selected = False
        self.is_initialized = False
        self.is_paused = False

    def select_source(self):
        raise NotImplementedError

    def initialize(self):
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()

        self.detection_thread = DetectionThread(
            video_path=getattr(self, 'video_path', None),
            camera_id=getattr(self, 'camera_id', 0),
            mode=self.mode
        )
        self.detection_thread.frame_signal.connect(self.update_frame)
        self.detection_thread.finished_signal.connect(self.on_finished)
        self.detection_thread.start()

        self.is_initialized = True
        self.is_paused = False
        self.init_btn.setText("重新初始化")
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("暂停")

    @Slot(np.ndarray, np.ndarray, list, int)
    def update_frame(self, original_frame, result_frame, detected_objects, frame_count):
        # 转换并显示原始画面
        original_rgb = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = original_rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(original_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.original_label.setPixmap(QPixmap.fromImage(qt_image).scaled(
            self.original_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        # 转换并显示结果画面
        result_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = result_rgb.shape
        bytes_per_line = ch * w
        qt_image_result = QImage(result_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.result_label.setPixmap(QPixmap.fromImage(qt_image_result).scaled(
            self.result_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        # 更新数量
        self.count_label.setText(str(len(detected_objects)))

        # 更新目标信息
        info_text = f"帧号: {frame_count}\n\n"
        if detected_objects:
            class_counts = {}
            for obj in detected_objects:
                class_name = obj['class_name']
                if class_name not in class_counts:
                    class_counts[class_name] = []
                class_counts[class_name].append(obj)

            for class_name, objs in class_counts.items():
                info_text += f"{class_name}: {len(objs)}个\n"
                for i, obj in enumerate(objs):
                    bbox = obj['bbox']
                    conf = obj['confidence']
                    info_text += f"  [{i + 1}] ID: N/A | 置信度: {conf:.2f}\n"
                    info_text += f"      坐标: ({bbox[0]}, {bbox[1]}) - ({bbox[2]}, {bbox[3]})\n"
        else:
            info_text += "未检测到目标"

        self.info_text.setText(info_text)

    def toggle_pause(self):
        if not self.detection_thread:
            return

        if self.is_paused:
            self.detection_thread.resume()
            self.pause_btn.setText("暂停")
            self.is_paused = False
        else:
            self.detection_thread.pause()
            self.pause_btn.setText("继续")
            self.is_paused = True

    def on_finished(self):
        self.is_initialized = False
        self.init_btn.setText("初始化")
        self.pause_btn.setEnabled(False)
        QMessageBox.information(self, "提示", "检测已完成")

    def go_back(self):
        if self.detection_thread and self.detection_thread.isRunning():
            reply = QMessageBox.question(self, "确认返回",
                                         "检测正在进行中，确定要返回吗？",
                                         QMessageBox.Yes | QMessageBox.No)
            if reply != QMessageBox.Yes:
                return
            self.detection_thread.stop()

        self.reset_state()
        self.main_window.stacked_widget.setCurrentIndex(0)

    def reset_state(self):
        self.source_selected = False
        self.is_initialized = False
        self.is_paused = False
        self.init_btn.setText("初始化")
        self.init_btn.setEnabled(False)
        self.pause_btn.setEnabled(False)
        self.pause_btn.setText("暂停")
        self.original_label.clear()
        self.result_label.clear()
        self.count_label.setText("0")
        self.info_text.clear()


class VideoDetectionPage(BaseDetectionPage):
    """视频检测界面"""

    def __init__(self, main_window):
        super().__init__(main_window, mode='video')

    def select_source(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv);;所有文件 (*)"
        )

        if file_path:
            self.video_path = file_path
            self.source_selected = True
            self.init_btn.setEnabled(True)
            self.select_btn.setText(f"已选择: {Path(file_path).name}")
            QMessageBox.information(self, "提示", "视频文件已选择，请点击'初始化'开始检测")


class CameraDetectionPage(BaseDetectionPage):
    """摄像头检测界面"""

    def __init__(self, main_window):
        super().__init__(main_window, mode='camera')
        self.camera_id = 0

    def select_source(self):
        camera_list = []
        for i in range(3):  # 检测前3个摄像头
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                camera_list.append(i)
                cap.release()

        if not camera_list:
            QMessageBox.warning(self, "警告", "未检测到可用的摄像头")
            return

        if len(camera_list) == 1:
            self.camera_id = camera_list[0]
        else:
            items = [f"摄像头 {i}" for i in camera_list]
            item, ok = QInputDialog.getItem(self, "选择摄像头",
                                            "请选择要使用的摄像头:",
                                            items, 0, False)
            if ok and item:
                self.camera_id = camera_list[items.index(item)]

        self.source_selected = True
        self.init_btn.setEnabled(True)
        self.select_btn.setText(f"摄像头 {self.camera_id}")
        QMessageBox.information(self, "提示", "摄像头已选择，请点击'初始化'开始检测")


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
