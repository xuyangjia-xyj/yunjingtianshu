import csv
import json
import os
import sys
import csv

import torch
from PIL import Image
from PyQt5 import QtCore, QtWidgets
from torchvision import transforms

from data_inf_36 import data_inf
from models.mobilenet import mobilenet as create_model
from ui import Ui_MainWindow

QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling)


class MainWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    """36 类中文蔬菜识别主界面"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setupUi(self)
        self._init_vars()
        self._load_model()
        self._connect_signals()

    # ---------- 初始化变量 ----------
    def _init_vars(self):
        self.img_path = ""
        self.folder = ""
        self.folder_list = []
        self.folder_num = 0
        self.folder_res = []

    # ---------- 模型加载（自动适配类别数） ----------
    def _load_model(self):
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        json_path = "data/class_indices.json"
        assert os.path.exists(json_path), f"类别映射文件不存在：{json_path}"
        with open(json_path, "r", encoding="utf-8") as f:
            self.class_indict = json.load(f)

        class_num = len(self.class_indict)  # 自动 15/36 自适应
        self.model = create_model(class_num=class_num).to(self.device)

        weight_path = "weights/best-epoch.pth"
        if os.path.exists(weight_path):
            self.model.load_state_dict(torch.load(weight_path, map_location=self.device))
            self.model.eval()
            self.label_status.setText(f"模型已加载 ({self.device})")
        else:
            self.label_status.setText("警告：未找到权重文件")

    # ---------- 信号连接 ----------
    def _connect_signals(self):
        self.pushButton_pic.clicked.connect(self.select_img)
        self.pushButton_pic_begin.clicked.connect(self.img_detect)
        self.pushButton_folder.clicked.connect(self.choose_folder)
        self.pushButton_folder_begin.clicked.connect(self.start_detect_folder)
        self.pushButton_data.clicked.connect(self.save_data)
        self.tableWidget.cellPressed.connect(self.getPosContent)

        self.timer_folder = QtCore.QTimer()
        self.timer_folder.timeout.connect(self.detect_folder_timer)

    # ---------- 单张检测 ----------
    def select_img(self):
        self.img_path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "打开图片", "", "*.png;*.jpg;;All Files(*)")
        if not self.img_path:
            return
        self.lineEdit_pic.setText("  " + self.img_path)
        try:
            Image.open(self.img_path).resize((331, 241)).save("test.png")
            self.label_pic.setStyleSheet("image: url(./test.png)")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "错误", f"无法加载图片：{str(e)}")

    def img_detect(self):
        if not self.img_path:
            QtWidgets.QMessageBox.warning(self, "提示", "请先选择一张图片")
            return
        
        self.tableWidget.setRowCount(1)
        self.tableWidget.clearContents()
        try:
            res, pro = self._predict(self.img_path)
            self.textEdit.setText(data_inf.get(res, ""))
            self.label_res.setText(res)
            self.label_pro.setText(pro)
            for col, data in enumerate(["1", self.img_path, res, pro]):
                self.tableWidget.setItem(0, col, QtWidgets.QTableWidgetItem(data))
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "错误", f"识别过程出错：{str(e)}")

    # ---------- 批量检测 ----------
    def choose_folder(self):
        self.folder = QtWidgets.QFileDialog.getExistingDirectory(self, "选择文件夹", "", QtWidgets.QFileDialog.ShowDirsOnly)
        if not self.folder:
            return
        self.lineEdit_folder.setText("  " + self.folder)

    def start_detect_folder(self):
        if not self.folder:
            QtWidgets.QMessageBox.warning(self, "提示", "请先选择一个文件夹")
            return
            
        if not self.timer_folder.isActive():
            try:
                self.folder_list = [os.path.join(self.folder, f) for f in os.listdir(self.folder)
                                   if f.lower().endswith((".png", ".jpg", ".jpeg"))]
                if not self.folder_list:
                    QtWidgets.QMessageBox.warning(self, "提示", "文件夹中没有图片文件")
                    return
                
                self.folder_num = 0
                self.folder_res = []
                self.tableWidget.setRowCount(len(self.folder_list))
                self.tableWidget.clearContents()
                self.timer_folder.start(30)
                self.pushButton_folder_begin.setText("停止检测")
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "错误", f"准备批量检测出错：{str(e)}")
        else:
            self.timer_folder.stop()
            self.pushButton_folder_begin.setText("批量检测")

    def detect_folder_timer(self):
        if self.folder_num >= len(self.folder_list):
            self.timer_folder.stop()
            self.pushButton_folder_begin.setText("批量检测")
            return
        
        img_path = self.folder_list[self.folder_num]
        try:
            Image.open(img_path).resize((331, 241)).save("test.png")
            self.label_pic.setStyleSheet("image: url(./test.png)")
            res, pro = self._predict(img_path)
            self.folder_res.append([str(self.folder_num + 1), img_path, res, pro])
            for col, data in enumerate([str(self.folder_num + 1), img_path, res, pro]):
                self.tableWidget.setItem(self.folder_num, col, QtWidgets.QTableWidgetItem(data))
            self.folder_num += 1
        except Exception as e:
            self.folder_res.append([str(self.folder_num + 1), img_path, "检测失败", "0%"])
            for col, data in enumerate([str(self.folder_num + 1), img_path, "检测失败", "0%"]):
                self.tableWidget.setItem(self.folder_num, col, QtWidgets.QTableWidgetItem(data))
            self.folder_num += 1

    # ---------- 公共预测 ----------
    def _predict(self, img_path):
        transform = transforms.Compose([
            transforms.Resize(int(224 * 1.143)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        img = Image.open(img_path).convert("RGB")
        img = transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = torch.squeeze(self.model(img)).cpu()
            prob = torch.softmax(out, dim=0)
        res = self.class_indict[str(int(torch.argmax(prob)))]
        pro = f"{float(prob.max()) * 100:.2f}%"
        return res, pro

    # ---------- 表格交互 ----------
    def getPosContent(self, row, col):
        try:
            data = self.folder_res[row]
            self.label_res.setText(data[2])
            self.label_pro.setText(data[3])
            self.textEdit.setText(data_inf.get(data[2], ""))
            Image.open(data[1]).resize((331, 241)).save("test.png")
            self.label_pic.setStyleSheet("image: url(./test.png)")
        except IndexError:
            pass

    # ---------- 保存 CSV ----------
    def save_data(self):
        if not self.folder_res:
            QtWidgets.QMessageBox.warning(self, "提示", "暂无数据可导出")
            return
        try:
            with open("output.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["序号", "图像路径", "识别类型", "置信度"])
                writer.writerows(self.folder_res)
            QtWidgets.QMessageBox.information(self, "完成", "数据已导出为 output.csv")
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "错误", f"保存数据出错：{str(e)}")


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())