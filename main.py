import sys
import os
import cv2
import numpy as np
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QGroupBox, QFileDialog,
    QMessageBox, QStatusBar, QFrame, QScrollArea, QComboBox
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QFileInfo
from PyQt5.QtGui import QImage, QPixmap, QFont, QIcon

from face_detector import FaceDetector
from face_whitener import FaceWhitener


def imread_chinese(path):
    nparr = np.fromfile(path, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img


def imwrite_chinese(path, img):
    ext = os.path.splitext(path)[1]
    cv2.imencode(ext, img)[1].tofile(path)


class CameraThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    
    def __init__(self, camera_index=0):
        super().__init__()
        self.camera_index = camera_index
        self.running = False
        self.cap = None
    
    def run(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.running = True
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.frame_ready.emit(frame)
            self.msleep(30)
    
    def stop(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
        self.wait()


class SmartAlbumApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.face_detector = FaceDetector()
        self.face_whitener = FaceWhitener()
        
        self.camera_thread = None
        self.current_frame = None
        self.processed_frame = None
        self.original_image = None
        
        self.is_detecting = False
        self.is_whitening = False
        self.auto_capture_smile = False
        self.whitening_intensity = 0.5
        
        self.photos_dir = "photos"
        self.photo_list = []
        self.current_photo_index = 0
        self._ensure_photos_dir()
        self._load_photo_list()
        
        self.init_ui()
    
    def _ensure_photos_dir(self):
        if not os.path.exists(self.photos_dir):
            os.makedirs(self.photos_dir)
    
    def _load_photo_list(self):
        self.photo_list = []
        if os.path.exists(self.photos_dir):
            files = [f for f in os.listdir(self.photos_dir) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
            self.photo_list = sorted(files, key=lambda x: os.path.getmtime(os.path.join(self.photos_dir, x)), reverse=True)
    
    def init_ui(self):
        self.setWindowTitle("智能相册 - 人脸检测与美白")
        self.setGeometry(100, 100, 1400, 850)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 10px 20px;
                font-size: 14px;
                border-radius: 5px;
                min-width: 100px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #4CAF50;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QLabel {
                font-size: 13px;
            }
            QSlider::groove:horizontal {
                height: 8px;
                background: #ddd;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #4CAF50;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
            QComboBox {
                padding: 5px;
                border-radius: 3px;
            }
        """)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        left_panel = self._create_left_panel()
        main_layout.addWidget(left_panel, stretch=3)
        
        right_panel = self._create_right_panel()
        main_layout.addWidget(right_panel, stretch=1)
        
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("就绪")
    
    def _create_left_panel(self):
        left_widget = QWidget()
        layout = QVBoxLayout(left_widget)
        
        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("""
            QLabel {
                background-color: #2c2c2c;
                border: 3px solid #4CAF50;
                border-radius: 10px;
            }
        """)
        self.video_label.setText("点击\"打开摄像头\"开始")
        self.video_label.setFont(QFont("Arial", 16))
        self.video_label.setStyleSheet(self.video_label.styleSheet() + "color: #888;")
        layout.addWidget(self.video_label)
        
        photo_browser_group = QGroupBox("照片浏览")
        photo_layout = QHBoxLayout(photo_browser_group)
        
        self.btn_prev_photo = QPushButton("◀ 上一张")
        self.btn_prev_photo.clicked.connect(self.prev_photo)
        self.btn_prev_photo.setEnabled(False)
        photo_layout.addWidget(self.btn_prev_photo)
        
        self.photo_info_label = QLabel("共 0 张照片")
        self.photo_info_label.setAlignment(Qt.AlignCenter)
        photo_layout.addWidget(self.photo_info_label)
        
        self.btn_next_photo = QPushButton("下一张 ▶")
        self.btn_next_photo.clicked.connect(self.next_photo)
        self.btn_next_photo.setEnabled(False)
        photo_layout.addWidget(self.btn_next_photo)
        
        layout.addWidget(photo_browser_group)
        
        camera_group = QGroupBox("摄像头控制")
        camera_layout = QHBoxLayout(camera_group)
        
        self.btn_open_camera = QPushButton("📷 打开摄像头")
        self.btn_open_camera.clicked.connect(self.toggle_camera)
        camera_layout.addWidget(self.btn_open_camera)
        
        self.btn_capture = QPushButton("📸 拍照保存")
        self.btn_capture.clicked.connect(self.capture_photo)
        self.btn_capture.setEnabled(False)
        camera_layout.addWidget(self.btn_capture)
        
        layout.addWidget(camera_group)
        
        file_group = QGroupBox("文件操作")
        file_layout = QHBoxLayout(file_group)
        
        self.btn_load_image = QPushButton("📁 加载图片")
        self.btn_load_image.clicked.connect(self.load_image)
        file_layout.addWidget(self.btn_load_image)
        
        self.btn_save_image = QPushButton("💾 保存结果")
        self.btn_save_image.clicked.connect(self.save_image)
        self.btn_save_image.setEnabled(False)
        file_layout.addWidget(self.btn_save_image)
        
        layout.addWidget(file_group)
        
        edit_group = QGroupBox("图片编辑")
        edit_layout = QHBoxLayout(edit_group)
        
        self.btn_flip_h = QPushButton("↔ 水平翻转")
        self.btn_flip_h.clicked.connect(self.flip_horizontal)
        self.btn_flip_h.setEnabled(False)
        edit_layout.addWidget(self.btn_flip_h)
        
        self.btn_flip_v = QPushButton("↕ 垂直翻转")
        self.btn_flip_v.clicked.connect(self.flip_vertical)
        self.btn_flip_v.setEnabled(False)
        edit_layout.addWidget(self.btn_flip_v)
        
        self.btn_crop = QPushButton("✂ 裁剪")
        self.btn_crop.clicked.connect(self.crop_image)
        self.btn_crop.setEnabled(False)
        edit_layout.addWidget(self.btn_crop)
        
        self.btn_reset = QPushButton("↺ 重置")
        self.btn_reset.clicked.connect(self.reset_image)
        self.btn_reset.setEnabled(False)
        edit_layout.addWidget(self.btn_reset)
        
        layout.addWidget(edit_group)
        
        return left_widget
    
    def _create_right_panel(self):
        right_widget = QWidget()
        layout = QVBoxLayout(right_widget)
        
        detect_group = QGroupBox("人脸检测")
        detect_layout = QVBoxLayout(detect_group)
        
        self.btn_detect = QPushButton("🔍 开启人脸检测")
        self.btn_detect.setCheckable(True)
        self.btn_detect.clicked.connect(self.toggle_detection)
        detect_layout.addWidget(self.btn_detect)
        
        self.detect_info_label = QLabel("检测状态: 关闭")
        detect_layout.addWidget(self.detect_info_label)
        
        layout.addWidget(detect_group)
        
        whiten_group = QGroupBox("人脸美白")
        whiten_layout = QVBoxLayout(whiten_group)
        
        self.btn_whiten = QPushButton("✨ 开启美白效果")
        self.btn_whiten.setCheckable(True)
        self.btn_whiten.clicked.connect(self.toggle_whitening)
        whiten_layout.addWidget(self.btn_whiten)
        
        intensity_label = QLabel("美白强度:")
        whiten_layout.addWidget(intensity_label)
        
        self.intensity_slider = QSlider(Qt.Horizontal)
        self.intensity_slider.setMinimum(0)
        self.intensity_slider.setMaximum(100)
        self.intensity_slider.setValue(50)
        self.intensity_slider.valueChanged.connect(self.update_whitening_intensity)
        whiten_layout.addWidget(self.intensity_slider)
        
        self.intensity_value_label = QLabel("当前强度: 50%")
        whiten_layout.addWidget(self.intensity_value_label)
        
        self.whiten_info_label = QLabel("美白状态: 关闭")
        whiten_layout.addWidget(self.whiten_info_label)
        
        layout.addWidget(whiten_group)
        
        smile_group = QGroupBox("笑脸抓拍")
        smile_layout = QVBoxLayout(smile_group)
        
        self.btn_smile_capture = QPushButton("😊 开启笑脸抓拍")
        self.btn_smile_capture.setCheckable(True)
        self.btn_smile_capture.clicked.connect(self.toggle_smile_capture)
        smile_layout.addWidget(self.btn_smile_capture)
        
        self.smile_info_label = QLabel("抓拍状态: 关闭")
        smile_layout.addWidget(self.smile_info_label)
        
        layout.addWidget(smile_group)
        
        info_group = QGroupBox("使用说明")
        info_layout = QVBoxLayout(info_group)
        
        info_text = QLabel(
            "1. 点击\"打开摄像头\"启动相机\n"
            "2. 勾选\"开启人脸检测\"检测人脸\n"
            "3. 勾选\"开启美白效果\"进行美白\n"
            "4. 调节滑块控制美白强度\n"
            "5. 勾选\"开启笑脸抓拍\"自动抓拍\n"
            "6. 点击\"拍照保存\"保存照片\n"
            "7. 使用编辑按钮翻转/裁剪图片\n"
            "8. 浏览已保存的照片"
        )
        info_text.setWordWrap(True)
        info_layout.addWidget(info_text)
        
        layout.addWidget(info_group)
        
        layout.addStretch()
        
        return right_widget
    
    def toggle_camera(self):
        if self.camera_thread is None or not self.camera_thread.running:
            self.camera_thread = CameraThread()
            self.camera_thread.frame_ready.connect(self.update_frame)
            self.camera_thread.start()
            
            self.btn_open_camera.setText("📷 关闭摄像头")
            self.btn_open_camera.setStyleSheet("background-color: #f44336;")
            self.btn_capture.setEnabled(True)
            self.statusBar.showMessage("摄像头已开启")
        else:
            self.camera_thread.stop()
            self.camera_thread = None
            
            self.btn_open_camera.setText("📷 打开摄像头")
            self.btn_open_camera.setStyleSheet("")
            self.btn_capture.setEnabled(False)
            self.video_label.setText("点击\"打开摄像头\"开始")
            self.statusBar.showMessage("摄像头已关闭")
    
    def update_frame(self, frame):
        self.current_frame = frame.copy()
        processed = frame.copy()
        
        if self.is_detecting or self.is_whitening or self.auto_capture_smile:
            faces = self.face_detector.detect_faces(processed)
            
            if self.is_whitening and len(faces) > 0:
                for face in faces:
                    processed = self.face_whitener.skin_whitening(processed, face)
            
            if self.is_detecting and len(faces) > 0:
                processed = self.face_detector.draw_faces(processed, faces, color=(0, 255, 0))
            
            if self.auto_capture_smile and len(faces) > 0:
                for face in faces:
                    if self.face_detector.detect_smile(processed, face):
                        self.auto_capture_photo()
                        break
            
            self.detect_info_label.setText(f"检测到 {len(faces)} 张人脸")
        else:
            self.detect_info_label.setText("检测状态: 关闭")
        
        self.processed_frame = processed
        self.display_image(processed)
    
    def display_image(self, image):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        h, w = image.shape[:2]
        bytes_per_line = 3 * w
        q_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(q_image)
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)
    
    def toggle_detection(self, checked):
        self.is_detecting = checked
        if checked:
            self.btn_detect.setText("🔍 关闭人脸检测")
            self.btn_detect.setStyleSheet("background-color: #2196F3;")
            self.statusBar.showMessage("人脸检测已开启")
        else:
            self.btn_detect.setText("🔍 开启人脸检测")
            self.btn_detect.setStyleSheet("")
            self.statusBar.showMessage("人脸检测已关闭")
    
    def toggle_whitening(self, checked):
        self.is_whitening = checked
        if checked:
            self.btn_whiten.setText("✨ 关闭美白效果")
            self.btn_whiten.setStyleSheet("background-color: #9C27B0;")
            self.whiten_info_label.setText("美白状态: 开启")
            self.statusBar.showMessage("人脸美白已开启")
        else:
            self.btn_whiten.setText("✨ 开启美白效果")
            self.btn_whiten.setStyleSheet("")
            self.whiten_info_label.setText("美白状态: 关闭")
            self.statusBar.showMessage("人脸美白已关闭")
    
    def toggle_smile_capture(self, checked):
        self.auto_capture_smile = checked
        if checked:
            self.btn_smile_capture.setText("😊 关闭笑脸抓拍")
            self.btn_smile_capture.setStyleSheet("background-color: #FF9800;")
            self.smile_info_label.setText("抓拍状态: 开启")
            self.statusBar.showMessage("笑脸抓拍已开启")
        else:
            self.btn_smile_capture.setText("😊 开启笑脸抓拍")
            self.btn_smile_capture.setStyleSheet("")
            self.smile_info_label.setText("抓拍状态: 关闭")
            self.statusBar.showMessage("笑脸抓拍已关闭")
    
    def update_whitening_intensity(self, value):
        self.whitening_intensity = value / 100.0
        self.face_whitener.set_intensity(self.whitening_intensity)
        self.intensity_value_label.setText(f"当前强度: {value}%")
    
    def capture_photo(self):
        if self.processed_frame is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(self.photos_dir, f"photo_{timestamp}.jpg")
            imwrite_chinese(filename, self.processed_frame)
            self._load_photo_list()
            self.current_photo_index = 0
            self._update_photo_browser()
            self.statusBar.showMessage(f"照片已保存: {filename}")
            QMessageBox.information(self, "保存成功", f"照片已保存到:\n{filename}")
    
    def auto_capture_photo(self):
        if self.processed_frame is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(self.photos_dir, f"smile_{timestamp}.jpg")
            imwrite_chinese(filename, self.processed_frame)
            self._load_photo_list()
            self.current_photo_index = 0
            self._update_photo_browser()
            self.statusBar.showMessage(f"笑脸抓拍成功: {filename}")
    
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            "",
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.gif)"
        )
        
        if file_path:
            image = imread_chinese(file_path)
            if image is not None:
                self.original_image = image.copy()
                self.current_frame = image.copy()
                
                faces = self.face_detector.detect_faces(image)
                
                if self.is_whitening and len(faces) > 0:
                    for face in faces:
                        image = self.face_whitener.skin_whitening(image, face)
                
                if self.is_detecting and len(faces) > 0:
                    image = self.face_detector.draw_faces(image, faces, color=(0, 255, 0))
                
                self.processed_frame = image
                self.display_image(image)
                self.btn_save_image.setEnabled(True)
                self.btn_flip_h.setEnabled(True)
                self.btn_flip_v.setEnabled(True)
                self.btn_crop.setEnabled(True)
                self.btn_reset.setEnabled(True)
                self.detect_info_label.setText(f"检测到 {len(faces)} 张人脸")
                self.statusBar.showMessage(f"已加载图片: {file_path}")
            else:
                QMessageBox.warning(self, "错误", "无法加载图片!")
    
    def save_image(self):
        if self.processed_frame is not None:
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "保存图片",
                "",
                "JPEG图片 (*.jpg);;PNG图片 (*.png)"
            )
            
            if file_path:
                imwrite_chinese(file_path, self.processed_frame)
                self.statusBar.showMessage(f"图片已保存: {file_path}")
                QMessageBox.information(self, "保存成功", f"图片已保存到:\n{file_path}")
    
    def flip_horizontal(self):
        if self.processed_frame is not None:
            self.processed_frame = cv2.flip(self.processed_frame, 1)
            self.display_image(self.processed_frame)
            self.statusBar.showMessage("已水平翻转")
    
    def flip_vertical(self):
        if self.processed_frame is not None:
            self.processed_frame = cv2.flip(self.processed_frame, 0)
            self.display_image(self.processed_frame)
            self.statusBar.showMessage("已垂直翻转")
    
    def crop_image(self):
        if self.processed_frame is not None:
            h, w = self.processed_frame.shape[:2]
            crop_w = int(w * 0.8)
            crop_h = int(h * 0.8)
            x = (w - crop_w) // 2
            y = (h - crop_h) // 2
            self.processed_frame = self.processed_frame[y:y+crop_h, x:x+crop_w]
            self.display_image(self.processed_frame)
            self.statusBar.showMessage("已裁剪图片")
    
    def reset_image(self):
        if self.original_image is not None:
            self.processed_frame = self.original_image.copy()
            self.display_image(self.processed_frame)
            self.statusBar.showMessage("已重置图片")
    
    def _update_photo_browser(self):
        total = len(self.photo_list)
        if total > 0:
            self.photo_info_label.setText(f"共 {total} 张照片 - 第 {self.current_photo_index + 1} 张")
            self.btn_prev_photo.setEnabled(self.current_photo_index > 0)
            self.btn_next_photo.setEnabled(self.current_photo_index < total - 1)
        else:
            self.photo_info_label.setText("共 0 张照片")
            self.btn_prev_photo.setEnabled(False)
            self.btn_next_photo.setEnabled(False)
    
    def prev_photo(self):
        if self.current_photo_index > 0:
            self.current_photo_index -= 1
            self._load_current_photo()
    
    def next_photo(self):
        if self.current_photo_index < len(self.photo_list) - 1:
            self.current_photo_index += 1
            self._load_current_photo()
    
    def _load_current_photo(self):
        if self.photo_list:
            file_path = os.path.join(self.photos_dir, self.photo_list[self.current_photo_index])
            image = imread_chinese(file_path)
            if image is not None:
                self.original_image = image.copy()
                self.processed_frame = image.copy()
                self.display_image(image)
                self.btn_save_image.setEnabled(True)
                self.btn_flip_h.setEnabled(True)
                self.btn_flip_v.setEnabled(True)
                self.btn_crop.setEnabled(True)
                self.btn_reset.setEnabled(True)
                self._update_photo_browser()
                self.statusBar.showMessage(f"已加载: {self.photo_list[self.current_photo_index]}")
    
    def closeEvent(self, event):
        if self.camera_thread is not None and self.camera_thread.running:
            self.camera_thread.stop()
        event.accept()


def main():
    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    window = SmartAlbumApp()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
