"""
MobileNet 训练脚本（适配已划分 train/val/test）
"""
import argparse
import os
import warnings

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from pathlib import Path
import pandas as pd
from PIL import Image

from my_dataset import MyDataSet
from models.mobilenet import mobilenet as create_model
from utils import train_one_epoch, evaluate
from read_split_data_v2 import read_split_data_v2

warnings.filterwarnings("ignore")


def draw(train, val, ca):
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.cla()
    plt.title('Accuracy' if ca == "acc" else 'Loss')
    plt.plot(train, label=f'train_{ca}')
    plt.plot(val, label=f'val_{ca}')
    plt.legend()
    plt.grid()
    plt.savefig(f'{ca}_curve.png')


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs("./weights", exist_ok=True)
    tb_writer = SummaryWriter()

    # 1. 读取已划分数据
    train_images_path, train_images_label, val_images_path, val_images_label, class_indices = read_split_data_v2(args.data_path)

    # 2. 数据增强
    img_size = 224
    data_transform = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        "val": transforms.Compose([
            transforms.Resize(int(img_size * 1.143)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    train_dataset = MyDataSet(images_path=train_images_path,
                              images_class=train_images_label,
                              transform=data_transform["train"])
    val_dataset = MyDataSet(images_path=val_images_path,
                            images_class=val_images_label,
                            transform=data_transform["val"])

    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                               num_workers=nw, pin_memory=True, collate_fn=train_dataset.collate_fn)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                             num_workers=nw, pin_memory=True, collate_fn=val_dataset.collate_fn)

    model = create_model(class_num=args.num_classes).to(device)

    if args.weights:
        assert os.path.exists(args.weights), "weights file not exist"
        model.load_state_dict(torch.load(args.weights, map_location=device))

    if args.freeze_layers:
        for name, para in model.named_parameters():
            if "head" not in name:
                para.requires_grad_(False)

    pg = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(pg, lr=args.lr, weight_decay=5E-2)

    best_val_loss = float('inf')
    train_loss_list, train_acc_list, val_loss_list, val_acc_list = [], [], [], []

    for epoch in range(args.epochs):
        # train
        train_loss, train_acc = train_one_epoch(model=model, optimizer=optimizer, data_loader=train_loader,
                                                device=device, epoch=epoch)
        # val
        val_loss, val_acc = evaluate(model=model, data_loader=val_loader, device=device, epoch=epoch)

        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc)
        val_loss_list.append(val_loss)
        val_acc_list.append(val_acc)

        tags = ["train_loss", "train_acc", "val_loss", "val_acc", "learning_rate"]
        tb_writer.add_scalar(tags[0], train_loss, epoch)
        tb_writer.add_scalar(tags[1], train_acc, epoch)
        tb_writer.add_scalar(tags[2], val_loss, epoch)
        tb_writer.add_scalar(tags[3], val_acc, epoch)
        tb_writer.add_scalar(tags[4], optimizer.param_groups[0]["lr"], epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "./weights/best-epoch.pth")
            print(f'--> best model saved at epoch {epoch}')

    # 3. （可选）测试集无标签推理
    test_dir = Path(args.data_path) / "test"
    if test_dir.exists():
        test_images = list(test_dir.rglob("*.*"))
        print(f"测试集: {len(test_images)} 张")
        model.eval()
        results = []
        with torch.no_grad():
            for img_path in test_images:
                img = Image.open(img_path).convert("RGB")
                img = data_transform["val"](img).unsqueeze(0).to(device)
                out = torch.softmax(model(img), dim=1)
                score, pred = torch.max(out, 1)
                results.append([str(img_path), list(class_indices.keys())[int(pred)], float(score)])
        pd.DataFrame(results, columns=["path", "pred", "prob"]).to_csv("test_pred.csv", index=False)
        print("测试推理完成，已保存 test_pred.csv")

    draw(train_acc_list, val_acc_list, 'acc')
    draw(train_loss_list, val_loss_list, 'loss')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_classes', type=int, default=len(os.listdir("data/train")))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--data-path', type=str, default="data")
    parser.add_argument('--weights', type=str, default='', help='initial weights path')
    parser.add_argument('--freeze-layers', type=bool, default=False)
    parser.add_argument('--device', default='cuda:0', help='device id (0 or 0,1 or cpu)')
    args = parser.parse_args()
    main(args)