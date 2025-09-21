import os
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from models.mobilenet import mobilenet as create_model
from data_inf_36 import data_inf
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

# 设置matplotlib中文字体
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]


class CropRecognitionTool:
    """农作物识别工具类"""
    
    def __init__(self, model_path=None, class_indices_path=None, device=None):
        # 默认路径设置
        self.model_path = model_path or "weights/best-epoch.pth"
        self.class_indices_path = class_indices_path or "data/class_indices.json"
        
        # 设备设置
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # 初始化模型和类别映射
        self.model = None
        self.class_indict = None
        self.transform = None
        
        # 加载模型和配置
        self.load_model()
        self._init_transform()
        
    def _init_transform(self):
        """初始化图像预处理转换"""
        self.transform = transforms.Compose([
            transforms.Resize(int(224 * 1.143)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        
    def load_model(self):
        """加载模型和类别映射"""
        # 设置环境变量以避免KMP重复库问题
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        
        # 加载类别映射文件
        if os.path.exists(self.class_indices_path):
            with open(self.class_indices_path, "r", encoding="utf-8") as f:
                self.class_indict = json.load(f)
        else:
            raise FileNotFoundError(f"类别映射文件不存在: {self.class_indices_path}")
        
        # 创建模型
        class_num = len(self.class_indict)
        self.model = create_model(class_num=class_num).to(self.device)
        
        # 加载模型权重
        if os.path.exists(self.model_path):
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            self.model.eval()
        else:
            print(f"警告: 未找到模型权重文件: {self.model_path}")
            print("将使用随机初始化的模型")
    
    def preprocess_image(self, image_path=None, image=None):
        """预处理图像"""
        if image is None:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"图像文件不存在: {image_path}")
            image = Image.open(image_path).convert("RGB")
        elif isinstance(image, np.ndarray):
            # 转换OpenCV图像(BGR)为PIL图像(RGB)
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # 应用预处理转换
        if self.transform:
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        return image_tensor
    
    def predict(self, image_path=None, image=None):
        """预测单张图像"""
        # 预处理图像
        image_tensor = self.preprocess_image(image_path, image)
        
        # 模型预测
        with torch.no_grad():
            out = torch.squeeze(self.model(image_tensor)).cpu()
            prob = torch.softmax(out, dim=0)
        
        # 获取预测结果
        pred_idx = int(torch.argmax(prob))
        pred_class = self.class_indict[str(pred_idx)]
        confidence = float(prob.max()) * 100
        
        # 获取详细信息
        detailed_info = data_inf.get(pred_class, "暂无详细信息")
        
        return {
            "class_name": pred_class,
            "confidence": confidence,
            "confidence_str": f"{confidence:.2f}%",
            "index": pred_idx,
            "detailed_info": detailed_info,
            "all_probabilities": prob.numpy().tolist()
        }
    
    def batch_predict(self, image_paths):
        """批量预测图像"""
        results = []
        for img_path in image_paths:
            try:
                result = self.predict(image_path=img_path)
                result["image_path"] = img_path
                results.append(result)
            except Exception as e:
                print(f"预测 {img_path} 出错: {str(e)}")
                results.append({
                    "image_path": img_path,
                    "class_name": "检测失败",
                    "confidence": 0,
                    "confidence_str": "0%",
                    "error": str(e)
                })
        return results
    
    def visualize_result(self, image_path=None, image=None, result=None, save_path=None):
        """可视化预测结果"""
        # 获取原始图像
        if image is None:
            image = Image.open(image_path).convert("RGB")
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # 如果没有结果，先进行预测
        if result is None:
            result = self.predict(image_path, image)
        
        # 创建图像和结果显示的画布
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        ax.imshow(image)
        
        # 添加预测结果文本
        text = f"预测结果: {result['class_name']}\n置信度: {result['confidence_str']}"
        ax.text(10, 30, text, fontsize=12, bbox=dict(facecolor='white', alpha=0.8))
        
        # 不显示坐标轴
        ax.axis('off')
        
        plt.tight_layout()
        
        # 保存图像或显示
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            return save_path
        else:
            # 对于GUI应用，返回图像数据
            canvas = FigureCanvas(fig)
            canvas.draw()
            buf = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close()
            return buf
    
    def process_camera_frame(self, frame):
        """处理摄像头帧"""
        # 调整帧大小以提高处理速度
        resized_frame = cv2.resize(frame, (640, 480))
        
        # 预测
        result = self.predict(image=resized_frame)
        
        # 在帧上绘制结果
        cv2.putText(resized_frame, 
                   f"{result['class_name']} ({result['confidence_str']})", 
                   (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 
                   0.8, 
                   (0, 255, 0), 
                   2)
        
        return resized_frame, result
    
    def get_top_k_predictions(self, image_path=None, image=None, k=3):
        """获取top-k预测结果"""
        # 预处理图像
        image_tensor = self.preprocess_image(image_path, image)
        
        # 模型预测
        with torch.no_grad():
            out = torch.squeeze(self.model(image_tensor)).cpu()
            prob = torch.softmax(out, dim=0)
        
        # 获取top-k结果
        top_k_probs, top_k_indices = torch.topk(prob, k)
        
        # 构建top-k结果列表
        top_k_results = []
        for i in range(k):
            idx = top_k_indices[i].item()
            class_name = self.class_indict[str(idx)]
            confidence = top_k_probs[i].item() * 100
            top_k_results.append({
                "class_name": class_name,
                "confidence": confidence,
                "confidence_str": f"{confidence:.2f}%",
                "index": idx
            })
        
        return top_k_results


# 提供便捷的函数接口
def get_recognizer(model_path=None, class_indices_path=None):
    """获取农作物识别器实例"""
    return CropRecognitionTool(model_path=model_path, class_indices_path=class_indices_path)


def recognize_image(image_path, model_path=None):
    """识别单张图像"""
    recognizer = CropRecognitionTool(model_path=model_path)
    return recognizer.predict(image_path=image_path)


def recognize_batch(image_paths, model_path=None):
    """批量识别图像"""
    recognizer = CropRecognitionTool(model_path=model_path)
    return recognizer.batch_predict(image_paths)


def visualize_recognition(image_path, save_path=None, model_path=None):
    """可视化识别结果"""
    recognizer = CropRecognitionTool(model_path=model_path)
    return recognizer.visualize_result(image_path=image_path, save_path=save_path)


def process_camera_stream(model_path=None):
    """处理摄像头流（生成器函数）"""
    recognizer = CropRecognitionTool(model_path=model_path)
    cap = cv2.VideoCapture(0)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            processed_frame, result = recognizer.process_camera_frame(frame)
            yield processed_frame, result
    finally:
        cap.release()


# 测试函数
if __name__ == "__main__":
    # 创建识别器实例
    print("正在初始化农作物识别工具...")
    recognizer = CropRecognitionTool()
    print(f"模型已加载到设备: {recognizer.device}")
    print(f"支持的类别数: {len(recognizer.class_indict)}")
    
    # 测试单张图像识别（如果有测试图像）
    test_image_path = "test.png"
    if os.path.exists(test_image_path):
        print(f"\n测试图像识别: {test_image_path}")
        result = recognizer.predict(image_path=test_image_path)
        print(f"预测结果: {result['class_name']}")
        print(f"置信度: {result['confidence_str']}")
        print(f"详细信息: {result['detailed_info'][:100]}...")
        
        # 测试top-k预测
        top_k = recognizer.get_top_k_predictions(image_path=test_image_path, k=3)
        print("\nTop-3预测结果:")
        for i, item in enumerate(top_k):
            print(f"{i+1}. {item['class_name']} ({item['confidence_str']})")
    else:
        print(f"\n未找到测试图像: {test_image_path}")
        print("请将测试图像放在当前目录下并重命名为'test.png'以测试识别功能")