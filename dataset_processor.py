import os
import cv2
import numpy as np
import json
import shutil
import random
from sklearn.model_selection import train_test_split
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
import torchvision.transforms as transforms


class DatasetProcessor:
    """农作物数据集处理工具类"""
    
    def __init__(self, root_dir="data"):
        """初始化数据集处理器
        
        Args:
            root_dir: 数据集根目录
        """
        self.root_dir = root_dir
        self.train_dir = os.path.join(root_dir, "train")
        self.test_dir = os.path.join(root_dir, "test")
        self.val_dir = os.path.join(root_dir, "val")
        self.indices_file = os.path.join(root_dir, "class_indices.json")
        
        # 创建必要的目录
        self._create_directories()
    
    def _create_directories(self):
        """创建必要的目录"""
        for dir_path in [self.root_dir, self.train_dir, self.test_dir, self.val_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
    
    def create_class_indices(self, classes, save=True):
        """创建类别索引文件
        
        Args:
            classes: 类别列表
            save: 是否保存到文件
        
        Returns:
            类别索引字典
        """
        class_indices = {i: cls for i, cls in enumerate(classes)}
        
        if save:
            with open(self.indices_file, "w", encoding="utf-8") as f:
                json.dump(class_indices, f, ensure_ascii=False, indent=2)
            print(f"类别索引已保存到 {self.indices_file}")
        
        return class_indices
    
    def load_class_indices(self):
        """加载类别索引文件
        
        Returns:
            类别索引字典
        """
        if os.path.exists(self.indices_file):
            with open(self.indices_file, "r", encoding="utf-8") as f:
                return json.load(f)
        else:
            print(f"未找到类别索引文件: {self.indices_file}")
            return None
    
    def split_dataset(self, source_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """划分数据集为训练集、验证集和测试集
        
        Args:
            source_dir: 源数据集目录
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
        """
        # 验证比例之和为1
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为1"
        
        # 获取所有类别
        classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
        
        # 创建类别索引
        class_indices = self.create_class_indices(classes)
        
        for cls in classes:
            cls_dir = os.path.join(source_dir, cls)
            images = [f for f in os.listdir(cls_dir) if self._is_image_file(f)]
            
            if len(images) == 0:
                continue
            
            # 划分数据集
            train_images, temp_images = train_test_split(images, train_size=train_ratio)
            val_images, test_images = train_test_split(temp_images, train_size=val_ratio/(val_ratio+test_ratio))
            
            # 复制图像到对应目录
            self._copy_images(cls, cls_dir, self.train_dir, train_images)
            self._copy_images(cls, cls_dir, self.val_dir, val_images)
            self._copy_images(cls, cls_dir, self.test_dir, test_images)
            
            print(f"类别 '{cls}' 划分完成: 训练集({len(train_images)}), 验证集({len(val_images)}), 测试集({len(test_images)})")
        
        print("数据集划分完成!")
    
    def _copy_images(self, cls, src_dir, dst_dir, images):
        """复制图像到目标目录
        
        Args:
            cls: 类别名称
            src_dir: 源目录
            dst_dir: 目标目录
            images: 图像文件名列表
        """
        # 创建目标类别目录
        cls_dst_dir = os.path.join(dst_dir, cls)
        if not os.path.exists(cls_dst_dir):
            os.makedirs(cls_dst_dir)
        
        # 复制图像
        for img in images:
            src_path = os.path.join(src_dir, img)
            dst_path = os.path.join(cls_dst_dir, img)
            shutil.copy2(src_path, dst_path)
    
    def _is_image_file(self, filename):
        """检查文件是否为图像文件
        
        Args:
            filename: 文件名
        
        Returns:
            是否为图像文件
        """
        img_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
        return any(filename.lower().endswith(ext) for ext in img_extensions)
    
    def augment_image(self, image_path, output_dir, num_augmentations=5):
        """图像增强
        
        Args:
            image_path: 原图像路径
            output_dir: 输出目录
            num_augmentations: 增强图像数量
        
        Returns:
            增强后的图像路径列表
        """
        # 确保输出目录存在
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 读取图像
        try:
            img = Image.open(image_path)
        except Exception as e:
            print(f"无法打开图像 {image_path}: {str(e)}")
            return []
        
        # 获取文件名和扩展名
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        
        augmented_paths = []
        
        # 定义增强操作
        augmentations = [
            self._rotate_image,
            self._flip_image,
            self._adjust_brightness,
            self._adjust_contrast,
            self._adjust_saturation,
            self._add_noise,
            self._blur_image,
            self._crop_image,
            self._resize_image
        ]
        
        # 应用增强操作
        for i in range(num_augmentations):
            # 随机选择增强操作
            aug_func = random.choice(augmentations)
            augmented_img = aug_func(img.copy())
            
            # 保存增强后的图像
            output_path = os.path.join(output_dir, f"{name}_aug_{i}{ext}")
            augmented_img.save(output_path)
            augmented_paths.append(output_path)
        
        return augmented_paths
    
    def augment_dataset(self, source_dir, output_dir, num_augmentations=5):
        """增强整个数据集
        
        Args:
            source_dir: 源数据集目录
            output_dir: 输出目录
            num_augmentations: 每个图像的增强数量
        """
        # 确保输出目录存在
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 获取所有类别
        classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
        
        for cls in classes:
            cls_src_dir = os.path.join(source_dir, cls)
            cls_dst_dir = os.path.join(output_dir, cls)
            
            # 创建类别输出目录
            if not os.path.exists(cls_dst_dir):
                os.makedirs(cls_dst_dir)
            
            # 获取所有图像
            images = [f for f in os.listdir(cls_src_dir) if self._is_image_file(f)]
            
            total_augmented = 0
            for img in images:
                img_path = os.path.join(cls_src_dir, img)
                # 复制原始图像
                shutil.copy2(img_path, os.path.join(cls_dst_dir, img))
                # 增强图像
                aug_paths = self.augment_image(img_path, cls_dst_dir, num_augmentations)
                total_augmented += len(aug_paths)
            
            print(f"类别 '{cls}' 增强完成: {len(images)} 原始图像, {total_augmented} 增强图像")
        
        print("数据集增强完成!")
    
    def _rotate_image(self, img):
        """旋转图像"""
        angle = random.randint(-15, 15)
        return img.rotate(angle, expand=True)
    
    def _flip_image(self, img):
        """翻转图像"""
        if random.random() > 0.5:
            return ImageOps.mirror(img)  # 水平翻转
        else:
            return ImageOps.flip(img)  # 垂直翻转
    
    def _adjust_brightness(self, img):
        """调整亮度"""
        factor = random.uniform(0.7, 1.3)
        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(factor)
    
    def _adjust_contrast(self, img):
        """调整对比度"""
        factor = random.uniform(0.7, 1.3)
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(factor)
    
    def _adjust_saturation(self, img):
        """调整饱和度"""
        factor = random.uniform(0.7, 1.3)
        enhancer = ImageEnhance.Color(img)
        return enhancer.enhance(factor)
    
    def _add_noise(self, img):
        """添加噪声"""
        img_array = np.array(img)
        row, col, ch = img_array.shape
        mean = 0
        var = 0.01
        sigma = var ** 0.5
        gauss = np.random.normal(mean, sigma, (row, col, ch))
        gauss = gauss.reshape(row, col, ch)
        noisy = img_array + gauss * 255
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy)
    
    def _blur_image(self, img):
        """模糊图像"""
        blur_radius = random.uniform(0.5, 2.0)
        return img.filter(ImageFilter.GaussianBlur(blur_radius))
    
    def _crop_image(self, img):
        """随机裁剪图像"""
        width, height = img.size
        crop_ratio = random.uniform(0.7, 0.95)
        crop_width = int(width * crop_ratio)
        crop_height = int(height * crop_ratio)
        
        left = random.randint(0, width - crop_width)
        top = random.randint(0, height - crop_height)
        right = left + crop_width
        bottom = top + crop_height
        
        return img.crop((left, top, right, bottom)).resize((width, height))
    
    def _resize_image(self, img):
        """调整图像大小"""
        width, height = img.size
        scale_factor = random.uniform(0.8, 1.2)
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        
        resized = img.resize((new_width, new_height))
        
        # 如果缩放后尺寸小于原尺寸，居中粘贴到原尺寸画布
        if scale_factor < 1.0:
            background = Image.new('RGB', (width, height), (0, 0, 0))
            paste_x = (width - new_width) // 2
            paste_y = (height - new_height) // 2
            background.paste(resized, (paste_x, paste_y))
            return background
        
        return resized
    
    def get_transform(self, phase="train", input_size=224):
        """获取数据转换操作
        
        Args:
            phase: 阶段 (train, val, test)
            input_size: 输入尺寸
        
        Returns:
            转换操作
        """
        if phase == "train":
            return transforms.Compose([
                transforms.RandomResizedCrop(input_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    def analyze_dataset(self):
        """分析数据集统计信息"""
        print("数据集统计信息:")
        
        # 加载类别索引
        class_indices = self.load_class_indices()
        if class_indices:
            print(f"总类别数: {len(class_indices)}")
        
        # 统计各数据集数量
        for dataset_type, dataset_dir in [("训练集", self.train_dir),
                                        ("验证集", self.val_dir),
                                        ("测试集", self.test_dir)]:
            if os.path.exists(dataset_dir):
                classes = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
                total_images = 0
                
                for cls in classes:
                    cls_dir = os.path.join(dataset_dir, cls)
                    images = [f for f in os.listdir(cls_dir) if self._is_image_file(f)]
                    total_images += len(images)
                    print(f"  {dataset_type} - {cls}: {len(images)} 张图片")
                
                print(f"  {dataset_type}总图片数: {total_images}")
            else:
                print(f"  {dataset_type}不存在")
    
    def normalize_dataset(self):
        """归一化数据集，确保每个类别的样本数量大致相同"""
        print("开始归一化数据集...")
        
        # 统计每个类别的样本数量
        class_counts = {}
        for cls in os.listdir(self.train_dir):
            cls_dir = os.path.join(self.train_dir, cls)
            if os.path.isdir(cls_dir):
                images = [f for f in os.listdir(cls_dir) if self._is_image_file(f)]
                class_counts[cls] = len(images)
        
        # 计算目标数量（使用中位数）
        if class_counts:
            median_count = int(np.median(list(class_counts.values())))
            print(f"目标样本数（中位数）: {median_count}")
            
            # 对每个类别进行增强或采样
            for cls, count in class_counts.items():
                cls_dir = os.path.join(self.train_dir, cls)
                images = [f for f in os.listdir(cls_dir) if self._is_image_file(f)]
                
                if count < median_count:
                    # 需要增强
                    num_to_augment = median_count - count
                    augment_ratio = max(1, num_to_augment // len(images))
                    print(f"增强类别 '{cls}': 从 {count} 到 {median_count}")
                    
                    # 增强图像
                    augmented = 0
                    while augmented < num_to_augment:
                        for img in images:
                            img_path = os.path.join(cls_dir, img)
                            aug_paths = self.augment_image(img_path, cls_dir, 1)
                            augmented += len(aug_paths)
                            if augmented >= num_to_augment:
                                break
                elif count > median_count:
                    # 需要采样
                    num_to_remove = count - median_count
                    print(f"采样类别 '{cls}': 从 {count} 到 {median_count}")
                    
                    # 随机选择要删除的图像
                    to_remove = random.sample(images, num_to_remove)
                    for img in to_remove:
                        os.remove(os.path.join(cls_dir, img))
            
            print("数据集归一化完成!")
        else:
            print("训练集为空，无法归一化")


if __name__ == "__main__":
    # 示例用法
    processor = DatasetProcessor()
    
    # 分析数据集
    processor.analyze_dataset()
    
    # 提示用户可以进行的操作
    print("\n可用功能:")
    print("1. 划分数据集 (split_dataset)")
    print("2. 增强数据集 (augment_dataset)")
    print("3. 归一化数据集 (normalize_dataset)")
    print("4. 创建类别索引 (create_class_indices)")
    
    # 简单的命令行交互
    choice = input("请输入要执行的功能编号 (1-4)，或按Enter退出: ")
    
    if choice == "1":
        source_dir = input("请输入源数据集目录路径: ")
        if os.path.exists(source_dir):
            processor.split_dataset(source_dir)
        else:
            print(f"源目录不存在: {source_dir}")
    elif choice == "2":
        source_dir = input("请输入源数据集目录路径: ")
        if os.path.exists(source_dir):
            output_dir = input("请输入输出数据集目录路径: ")
            num_aug = int(input("请输入每个图像的增强数量: ") or "5")
            processor.augment_dataset(source_dir, output_dir, num_aug)
        else:
            print(f"源目录不存在: {source_dir}")
    elif choice == "3":
        processor.normalize_dataset()
    elif choice == "4":
        classes_str = input("请输入类别列表（用逗号分隔）: ")
        classes = [c.strip() for c in classes_str.split(",")]
        processor.create_class_indices(classes)