import os
import sys
import cv2
import time
from PyQt5 import QtCore, QtGui, QtWidgets
import torch

# 导入识别工具
from detect_tools import CropRecognitionTool


class CameraRecognitionWindow(QtWidgets.QMainWindow):
    """摄像头农作物识别窗口"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("摄像头农作物实时识别")
        self.setGeometry(100, 100, 800, 650)
        
        # 初始化变量
        self.cap = None
        self.recognizer = None
        self.timer = QtCore.QTimer(self)
        self.is_recognizing = False
        self.frame_count = 0
        self.start_time = 0
        self.fps = 0
        
        # 创建UI
        self._init_ui()
        
        # 连接信号和槽
        self._connect_signals()
        
        # 初始化识别器
        self._init_recognizer()
    
    def _init_ui(self):
        """初始化用户界面"""
        # 创建主布局
        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QVBoxLayout(central_widget)
        
        # 创建顶部控制栏
        control_layout = QtWidgets.QHBoxLayout()
        
        # 摄像头选择下拉框
        self.camera_combo = QtWidgets.QComboBox()
        self.camera_combo.addItem("摄像头 0")
        self.camera_combo.addItem("摄像头 1")
        self.camera_combo.addItem("摄像头 2")
        control_layout.addWidget(QtWidgets.QLabel("选择摄像头:"))
        control_layout.addWidget(self.camera_combo)
        
        # 启动/停止按钮
        self.start_stop_btn = QtWidgets.QPushButton("启动摄像头")
        control_layout.addWidget(self.start_stop_btn)
        
        # 识别开关
        self.recognition_toggle = QtWidgets.QPushButton("开启识别")
        self.recognition_toggle.setEnabled(False)
        control_layout.addWidget(self.recognition_toggle)
        
        # 拍照按钮
        self.capture_btn = QtWidgets.QPushButton("拍照")
        self.capture_btn.setEnabled(False)
        control_layout.addWidget(self.capture_btn)
        
        # 保存结果按钮
        self.save_btn = QtWidgets.QPushButton("保存结果")
        self.save_btn.setEnabled(False)
        control_layout.addWidget(self.save_btn)
        
        # 状态标签
        self.status_label = QtWidgets.QLabel("就绪")
        control_layout.addWidget(self.status_label)
        control_layout.addStretch()
        
        main_layout.addLayout(control_layout)
        
        # 创建图像显示标签
        self.image_label = QtWidgets.QLabel()
        self.image_label.setAlignment(QtCore.Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        main_layout.addWidget(self.image_label)
        
        # 创建结果显示区域
        result_group = QtWidgets.QGroupBox("识别结果")
        result_layout = QtWidgets.QVBoxLayout()
        
        # 结果标签
        self.result_label = QtWidgets.QLabel("等待识别...")
        self.result_label.setWordWrap(True)
        self.result_label.setMinimumHeight(80)
        result_layout.addWidget(self.result_label)
        
        result_group.setLayout(result_layout)
        main_layout.addWidget(result_group)
        
        # 创建底部状态栏
        self.statusBar().showMessage("就绪")
    
    def _connect_signals(self):
        """连接信号和槽"""
        self.start_stop_btn.clicked.connect(self.toggle_camera)
        self.recognition_toggle.clicked.connect(self.toggle_recognition)
        self.capture_btn.clicked.connect(self.capture_image)
        self.save_btn.clicked.connect(self.save_results)
        self.timer.timeout.connect(self.update_frame)
    
    def _init_recognizer(self):
        """初始化识别器"""
        try:
            self.status_label.setText("正在加载识别模型...")
            self.recognizer = CropRecognitionTool()
            device = "GPU" if torch.cuda.is_available() else "CPU"
            self.status_label.setText(f"模型已加载 ({device})")
        except Exception as e:
            self.status_label.setText(f"模型加载失败: {str(e)}")
            QtWidgets.QMessageBox.critical(self, "错误", f"无法初始化识别模型: {str(e)}")
    
    def toggle_camera(self):
        """切换摄像头开关"""
        if self.cap is None or not self.cap.isOpened():
            # 打开摄像头
            camera_id = self.camera_combo.currentIndex()
            self.cap = cv2.VideoCapture(camera_id)
            
            if self.cap.isOpened():
                self.start_stop_btn.setText("停止摄像头")
                self.recognition_toggle.setEnabled(True)
                self.capture_btn.setEnabled(True)
                self.status_label.setText(f"摄像头 {camera_id} 已启动")
                self.timer.start(30)  # 大约33fps
                self.start_time = time.time()
                self.frame_count = 0
            else:
                self.status_label.setText(f"无法打开摄像头 {camera_id}")
                self.cap = None
        else:
            # 关闭摄像头
            self.timer.stop()
            self.cap.release()
            self.cap = None
            self.start_stop_btn.setText("启动摄像头")
            self.recognition_toggle.setText("开启识别")
            self.recognition_toggle.setEnabled(False)
            self.capture_btn.setEnabled(False)
            self.save_btn.setEnabled(False)
            self.is_recognizing = False
            self.image_label.clear()
            self.result_label.setText("等待识别...")
            self.status_label.setText("摄像头已停止")
    
    def toggle_recognition(self):
        """切换识别功能开关"""
        self.is_recognizing = not self.is_recognizing
        if self.is_recognizing:
            self.recognition_toggle.setText("关闭识别")
            self.status_label.setText("正在进行实时识别...")
        else:
            self.recognition_toggle.setText("开启识别")
            self.status_label.setText("摄像头已启动 (未识别)")
            self.result_label.setText("识别已关闭")
    
    def update_frame(self):
        """更新摄像头画面"""
        if self.cap is None or not self.cap.isOpened():
            return
        
        # 读取帧
        ret, frame = self.cap.read()
        if not ret:
            self.status_label.setText("无法获取图像帧")
            return
        
        # 计算FPS
        self.frame_count += 1
        elapsed_time = time.time() - self.start_time
        if elapsed_time >= 1.0:
            self.fps = self.frame_count / elapsed_time
            self.frame_count = 0
            self.start_time = time.time()
        
        # 在帧上显示FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # 如果开启识别
        if self.is_recognizing and self.recognizer:
            try:
                # 处理帧并进行识别
                processed_frame, result = self.recognizer.process_camera_frame(frame)
                
                # 更新结果显示
                result_text = f"识别结果: {result['class_name']}\n"
                result_text += f"置信度: {result['confidence_str']}\n\n"
                result_text += f"详细信息: {result['detailed_info'][:150]}..."
                self.result_label.setText(result_text)
                
                # 启用保存按钮
                self.save_btn.setEnabled(True)
                
                # 更新显示帧
                frame = processed_frame
            except Exception as e:
                self.status_label.setText(f"识别出错: {str(e)}")
                
        # 转换为Qt图像格式并显示
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QtGui.QImage(rgb_image.data, w, h, bytes_per_line, QtGui.QImage.Format_RGB888)
        
        # 调整图像大小以适应标签
        scaled_image = qt_image.scaled(self.image_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        self.image_label.setPixmap(QtGui.QPixmap.fromImage(scaled_image))
    
    def capture_image(self):
        """拍照功能"""
        if self.cap is None or not self.cap.isOpened():
            return
        
        # 读取当前帧
        ret, frame = self.cap.read()
        if not ret:
            return
        
        # 创建保存目录
        save_dir = "captured_images"
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # 生成文件名
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(save_dir, f"capture_{timestamp}.jpg")
        
        # 保存图像
        cv2.imwrite(file_path, frame)
        self.status_label.setText(f"图像已保存: {file_path}")
        
        # 如果开启了识别，对保存的图像也进行识别
        if self.is_recognizing and self.recognizer:
            try:
                result = self.recognizer.predict(image_path=file_path)
                result_text = f"识别结果: {result['class_name']}\n"
                result_text += f"置信度: {result['confidence_str']}\n\n"
                result_text += f"详细信息: {result['detailed_info']}"
                
                # 保存识别结果到文本文件
                txt_path = os.path.splitext(file_path)[0] + ".txt"
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(result_text)
                
                self.status_label.setText(f"图像和识别结果已保存: {file_path}")
            except Exception as e:
                self.status_label.setText(f"保存图像成功，但识别失败: {str(e)}")
    
    def save_results(self):
        """保存当前识别结果"""
        if not self.is_recognizing or not self.result_label.text().startswith("识别结果"):
            QtWidgets.QMessageBox.warning(self, "提示", "暂无识别结果可保存")
            return
        
        # 创建保存目录
        save_dir = "recognition_results"
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # 生成文件名
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        file_path = os.path.join(save_dir, f"result_{timestamp}.txt")
        
        # 保存结果
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(self.result_label.text())
        
        self.status_label.setText(f"识别结果已保存: {file_path}")
        QtWidgets.QMessageBox.information(self, "完成", f"识别结果已保存到:\n{file_path}")
    
    def closeEvent(self, event):
        """窗口关闭事件处理"""
        # 停止定时器
        self.timer.stop()
        
        # 释放摄像头
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        
        # 接受关闭事件
        event.accept()


def main():
    """主函数"""
    # 设置高DPI支持
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling)
    
    # 创建应用程序
    app = QtWidgets.QApplication(sys.argv)
    
    # 创建并显示窗口
    window = CameraRecognitionWindow()
    window.show()
    
    # 运行应用程序
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()