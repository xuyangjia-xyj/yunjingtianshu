# 农作物识别系统

这是一个基于PyQt5和PyTorch的农作物识别系统，可以识别36种常见农作物。系统提供图形界面和Web服务两种使用方式。

## 功能特点

- 基于MobileNet深度学习模型的36类农作物图像识别
- 提供桌面GUI界面（PyQt5）和Web服务（Flask）
- 支持单张图片识别和批量图片识别
- 支持摄像头实时识别
- 结果可视化展示和数据导出功能
- 提供农业问答AI助手功能

## 环境要求

- Python 3.8+
- PyTorch
- OpenCV
- PyQt5
- Flask
- NumPy
- PIL (Pillow)
- ultralytics (YOLO)

## 安装依赖

```bash
pip install torch torchvision opencv-python numpy pillow pyqt5 flask ultralytics pandas matplotlib
```

## 文件结构

- `MainProgram.py`: 桌面GUI主程序
- `app.py`: Flask Web服务
- `Config.py`: 系统配置文件
- `detect_tools.py`: 识别工具类
- `CameraTest.py`: 摄像头测试程序
- `dataset_processor.py`: 数据集处理模块
- `models/mobilenet.py`: MobileNet模型定义
- `my_dataset.py`: 自定义数据集类
- `train.py`: 模型训练脚本（用户已训练完成）
- `predict.py`: 模型预测脚本
- `utils.py`: 工具函数集
- `data_inf_36.py`: 农作物数据字典
- `data/class_indices.json`: 类别映射文件

## 使用方法

### 1. 桌面GUI界面

运行主程序启动图形界面：

```bash
python MainProgram.py
```

功能：
- 点击"加载图片"按钮选择单张图片进行识别
- 点击"批量识别"按钮选择文件夹进行批量识别
- 识别结果会显示在表格中，并可预览图片
- 点击"导出数据"按钮将结果导出为CSV文件

### 2. Web服务

启动Flask Web服务：

```bash
python app.py
```

服务默认运行在 http://localhost:5000

API接口：
- `/api/recognize`: 图片识别接口，支持POST请求，接收base64编码的图片数据
- `/api/agriculture-qa`: 农业问答接口，支持POST请求
- `/api/region`: 区域数据接口
- `/api/top5`: TOP5种植点数据接口
- `/api/alerts`: 预警中心接口

### 3. 摄像头实时识别

运行摄像头测试程序：

```bash
python CameraTest.py
```

功能：
- 选择摄像头设备
- 实时显示摄像头画面并进行识别
- 支持拍照和保存识别结果

## 模型说明

- 系统使用MobileNet深度学习模型进行图像分类
- 支持自动适配15类或36类农作物识别
- 模型文件应放置在`models`目录下

## 数据说明

- `data/class_indices.json`包含36种农作物的类别映射
- `data_inf_36.py`包含每种农作物的详细描述信息
- 区域数据和种植点数据支持JSON和CSV两种格式，放置在`data`目录下

## 注意事项

1. 确保模型文件存在并且路径正确
2. 对于中文显示问题，程序已做处理，但可能需要根据操作系统调整字体设置
3. Web服务中的农业问答功能需要配置相关API密钥
4. 摄像头识别功能依赖系统摄像头设备

## 常见问题

1. 识别准确率不高：可尝试调整模型参数或使用更适合的预训练模型
2. 程序崩溃：检查依赖安装是否完整，特别是PyTorch和CUDA版本是否匹配
3. 中文显示乱码：确保系统安装了中文字体

## 免责声明

本系统仅作为学习和研究使用，实际农业生产决策请结合专业知识和实地考察。