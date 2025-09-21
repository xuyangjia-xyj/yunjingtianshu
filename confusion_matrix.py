import os
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from my_dataset import MyDataSet
from models.mobilenet import mobilenet as create_model


@torch.no_grad()
def predict(img_path, model, device, transform):
    img = Image.open(img_path).convert('RGB')
    img = transform(img).unsqueeze(0).to(device)
    out = torch.softmax(model(img), dim=1)
    return int(torch.argmax(out, 1))


from pathlib import Path

def _scan(split_dir, name2idx):
    """中文文件夹名 → 数字索引"""
    paths, labels = [], []
    for cls_dir in split_dir.iterdir():
        if not cls_dir.is_dir():
            continue
        name = cls_dir.name          # 中文文件夹名
        if name not in name2idx:
            print(f"[警告] 文件夹 {name} 不在类别列表中，已跳过")
            continue
        label = name2idx[name]       # 查表得索引
        for img_path in cls_dir.glob("*.*"):
            paths.append(str(img_path))
            labels.append(label)
    return paths, labels


def main():
    # 1. 自动读取 36 类映射
    json_path = 'D:/vegetable/mobile_net_vegetable_02/data/class_indices.json'
    with open(json_path, 'r', encoding='utf-8') as f:
        class_indices = json.load(f)          # {"0":"苹果", ...}
    idx2label = {int(k): v for k, v in class_indices.items()}
    name2idx = {v: int(k) for k, v in class_indices.items()}  # 中文→数字

    classes = [idx2label[i] for i in range(len(idx2label))]

    # 2. 数据变换
    transform = transforms.Compose([
        transforms.Resize(int(224 * 1.143)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. 扫描验证集（中文文件夹）
    data_path = Path('data')                  # 根目录
    val_dir = data_path / "val"               # 中文文件夹
    val_images_path, val_images_label = _scan(val_dir, name2idx)

    if len(val_images_path) == 0:
        raise RuntimeError("未扫描到任何图片，请检查文件夹路径及名称是否匹配！")

    # 4. 模型加载（36 类）
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = create_model(class_num=len(classes)).to(device)
    weight = 'weights/best-epoch.pth'         # 36 类 checkpoint
    model.load_state_dict(torch.load(weight, map_location=device))
    model.eval()

    # 5. 批量推理
    y_true, y_pred = val_images_label, []
    with torch.no_grad():
        for img_path in val_images_path:
            img = Image.open(img_path).convert('RGB')
            img = transform(img).unsqueeze(0).to(device)
            out = torch.softmax(model(img), dim=1)
            y_pred.append(int(torch.argmax(out, 1)))

    # 6. 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    # 7. 绘图
    plt.figure(figsize=(14, 12))
    plt.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha='right')
    plt.yticks(tick_marks, classes)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title(f'Normalized Confusion Matrix (acc={np.trace(cm) / cm.sum():.2f})')

    for i, j in np.ndindex(cm_norm.shape):
        if cm_norm[i, j] > 0.01:
            plt.text(j, i, f'{cm_norm[i, j]:.2f}', ha='center', va='center',
                     color='white' if cm_norm[i, j] > 0.5 else 'black')
    plt.tight_layout()
    plt.savefig('confusion_matrix_36.png', dpi=300)
    plt.show()
    print('混淆矩阵已保存：confusion_matrix_36.png')