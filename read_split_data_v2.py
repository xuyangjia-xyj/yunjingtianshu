import os
from pathlib import Path


def read_split_data_v2(root: str):
    """
    root 下必须存在 train/ 和 val/ 两个文件夹，按子文件夹名作为类别
    返回：train_paths, train_labels, val_paths, val_labels, class_indices
    """
    root = Path(root)
    train_dir = root / "train"
    val_dir = root / "val"
    assert train_dir.exists() and val_dir.exists(), "请在 root 下放置 train/ 和 val/ 两个文件夹"

    classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    class_indices = {cls: idx for idx, cls in enumerate(classes)}

    def _scan(split_dir):
        paths, labels = [], []
        for cls_dir in split_dir.iterdir():
            if not cls_dir.is_dir():
                continue
            label = class_indices[cls_dir.name]
            for img_path in cls_dir.glob("*.*"):
                paths.append(str(img_path))
                labels.append(label)
        return paths, labels

    train_paths, train_labels = _scan(train_dir)
    val_paths, val_labels = _scan(val_dir)

    print(f"类别: {class_indices}")
    print(f"训练集: {len(train_paths)} 张")
    print(f"验证集: {len(val_paths)} 张")
    return train_paths, train_labels, val_paths, val_labels, class_indices