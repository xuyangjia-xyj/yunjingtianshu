#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断图像识别功能的脚本"""

import os
import sys
import json
import cv2
import numpy as np
import base64
from PIL import Image
import io
from ultralytics import YOLO

def load_and_test_model():
    """加载模型并进行简单测试"""
    print("===== 测试模型加载 =====")
    try:
        model_path = 'models/Common-Weed-and-Crop.pt'
        if not os.path.exists(model_path):
            print(f"错误：模型文件不存在: {model_path}")
            return None
        
        print(f"模型文件大小: {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")
        
        # 尝试加载模型
        model = YOLO(model_path, task='detect')
        print("模型加载成功！")
        
        # 获取模型信息
        print(f"模型类别数: {len(model.names)}")
        print(f"模型类别: {model.names}")
        
        return model
    except Exception as e:
        print(f"加载模型失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def test_image_processing():
    """测试图像处理功能"""
    print("\n===== 测试图像处理 =====")
    try:
        # 创建一个简单的测试图像
        test_img = np.zeros((400, 400, 3), dtype=np.uint8)
        cv2.rectangle(test_img, (100, 100), (300, 300), (0, 255, 0), -1)
        
        # 测试base64转换
        # 转换为PIL图像
        pil_img = Image.fromarray(cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB))
        
        # 转换为base64
        buffer = io.BytesIO()
        pil_img.save(buffer, format='JPEG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        print(f"转换为base64后数据长度: {len(img_str)} 字节")
        
        # 转换回OpenCV图像
        img_data = base64.b64decode(img_str)
        pil_img_back = Image.open(io.BytesIO(img_data))
        cv2_img_back = cv2.cvtColor(np.array(pil_img_back), cv2.COLOR_RGB2BGR)
        
        print(f"图像恢复后尺寸: {cv2_img_back.shape}")
        print("图像处理测试通过！")
        
        return img_str
    except Exception as e:
        print(f"图像处理失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def test_inference(model, base64_img):
    """测试模型推理"""
    if model is None:
        print("跳过推理测试：模型未加载")
        return
    
    print("\n===== 测试模型推理 =====")
    try:
        # 转换base64为OpenCV图像
        img_data = base64.b64decode(base64_img)
        pil_img = Image.open(io.BytesIO(img_data))
        cv2_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        # 运行推理
        results = model(cv2_img)[0]
        
        # 打印结果
        print(f"检测到 {len(results.boxes)} 个目标")
        
        if len(results.boxes) > 0:
            # 获取检测框信息
            boxes = results.boxes
            locations = boxes.xyxy.tolist()  # 检测框坐标
            confidences = boxes.conf.tolist()  # 置信度
            class_ids = boxes.cls.tolist()  # 类别ID
            
            # 打印检测结果
            for i, (location, confidence, class_id) in enumerate(zip(locations, confidences, class_ids)):
                class_name = model.names[int(class_id)]
                print(f"目标 {i+1}: {class_name}，置信度: {confidence:.2f}")
                print(f"  位置: {[int(coord) for coord in location]}")
        
        print("推理测试完成！")
    except Exception as e:
        print(f"推理失败: {str(e)}")
        import traceback
        traceback.print_exc()

def main():
    """主函数"""
    print("===== 图像识别功能诊断工具 =====")
    
    # 检查依赖
    print("\n===== 检查依赖 =====")
    print(f"Python版本: {sys.version}")
    
    try:
        import cv2
        print(f"OpenCV版本: {cv2.__version__}")
    except ImportError:
        print("错误：未安装OpenCV")
        
    try:
        import numpy
        print(f"NumPy版本: {numpy.__version__}")
    except ImportError:
        print("错误：未安装NumPy")
        
    try:
        from PIL import Image
        print(f"PIL/Pillow版本: {Image.__version__}")
    except ImportError:
        print("错误：未安装PIL/Pillow")
        
    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"Ultralytics版本: {ultralytics.__version__}")
    except ImportError:
        print("错误：未安装Ultralytics")
    
    # 加载模型
    model = load_and_test_model()
    
    # 测试图像处理
    base64_img = test_image_processing()
    
    # 测试推理
    if base64_img:
        test_inference(model, base64_img)
    
    print("\n===== 诊断完成 =====")

if __name__ == '__main__':
    main()