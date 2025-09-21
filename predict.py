import os
import json
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from models.mobilenet import mobilenet as create_model


def main(img_path):
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    img_size = 224
    data_transform = transforms.Compose([
        transforms.Resize(int(img_size * 1.143)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    assert os.path.exists(img_path), f"file: '{img_path}' does not exist."
    img = Image.open(img_path).convert('RGB')   # 强制 RGB
    plt.imshow(img)          # 可选：显示原图
    img = data_transform(img)
    img = torch.unsqueeze(img, dim=0).to(device)

    # 读取类别映射（自动适配 15/36 类）
    json_path = 'data/class_indices.json'
    assert os.path.exists(json_path), f"file: '{json_path}' does not exist."
    with open(json_path, 'r', encoding='utf-8') as f:
        class_indict = json.load(f)

    # 自动统计类别数
    class_num = len(class_indict)
    model = create_model(class_num=class_num).to(device)

    # 加载权重
    model_weight_path = "weights/best-epoch.pth"
    assert os.path.exists(model_weight_path), f"权重: '{model_weight_path}' 不存在"
    model.load_state_dict(torch.load(model_weight_path, map_location=device))
    model.eval()

    # 推理
    with torch.no_grad():
        output = torch.squeeze(model(img)).cpu()
        predict = torch.softmax(output, dim=0)
        predict_cla = torch.argmax(predict).numpy()

    # 打印各类概率
    for i in range(len(predict)):
        print(f"class: {class_indict[str(i)]:10}   prob: {predict[i].item():.3f}")

    # 返回 Top-1 结果
    res = class_indict[str(int(predict_cla))]
    num = f"{predict.max().item() * 100:.2f}%"
    print(res, num)
    return res, num


if __name__ == '__main__':
    img_path = r"data/test/apple/Image_1.jpg"
    main(img_path)