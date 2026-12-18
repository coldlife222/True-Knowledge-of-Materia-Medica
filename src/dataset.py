"""数据集加载：读取 data_root/{train,test}/<类别>/*.jpg，按类别分层切出验证集。"""
import json
import os
import random

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def ensure_classes(data_root):
    """按类别名排序生成并固化 classes.json，保证训练/推理类别顺序一致。"""
    path = os.path.join(data_root, "classes.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    train_dir = os.path.join(data_root, "train")
    classes = sorted(
        d for d in os.listdir(train_dir)
        if os.path.isdir(os.path.join(train_dir, d))
    )
    with open(path, "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)
    return classes


def scan_split(data_root, classes, split="train", val_ratio=0.15, seed=42):
    """返回 [(相对路径, label)]。split=train时再按类别分层切出 val。"""
    if split == "test":
        folder = os.path.join(data_root, "test")
        items = []
        for li, name in enumerate(classes):
            d = os.path.join(folder, name)
            if not os.path.isdir(d):
                continue
            for fn in sorted(os.listdir(d)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    items.append((os.path.join("test", name, fn), li))
        return items

    folder = os.path.join(data_root, "train")
    train_items, val_items = [], []
    for li, name in enumerate(classes):
        d = os.path.join(folder, name)
        if not os.path.isdir(d):
            continue
        files = sorted(fn for fn in os.listdir(d)
                       if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
        rnd = random.Random(seed * 1000 + li)
        rnd.shuffle(files)
        n_val = max(1, int(round(len(files) * val_ratio)))
        val_items += [(os.path.join("train", name, fn), li) for fn in files[:n_val]]
        train_items += [(os.path.join("train", name, fn), li) for fn in files[n_val:]]
    return train_items if split == "train" else val_items


def build_transforms(input_size=224, train=True):
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(input_size, scale=(0.65, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class HerbDataset(Dataset):
    def __init__(self, data_root, items, transform):
        self.data_root = data_root
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        rel, label = self.items[idx]
        img = Image.open(os.path.join(self.data_root, rel)).convert("RGB")
        return self.transform(img), label


def make_loaders(cfg):
    root = cfg["data_root"]
    size = int(cfg.get("input_size", 224))
    classes = ensure_classes(root)
    train_items = scan_split(root, classes, "train", cfg.get("val_ratio", 0.15), cfg.get("seed", 42))
    val_items = scan_split(root, classes, "val", cfg.get("val_ratio", 0.15), cfg.get("seed", 42))
    test_items = scan_split(root, classes, "test")
    ds_tr = HerbDataset(root, train_items, build_transforms(size, True))
    ds_va = HerbDataset(root, val_items, build_transforms(size, False))
    ds_te = HerbDataset(root, test_items, build_transforms(size, False))
    nw = int(cfg.get("num_workers", 0))
    bs = int(cfg.get("batch_size", 32))
    return {
        "classes": classes,
        "train": DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=nw, drop_last=False),
        "val": DataLoader(ds_va, batch_size=bs, shuffle=False, num_workers=nw),
        "test": DataLoader(ds_te, batch_size=bs, shuffle=False, num_workers=nw),
        "sizes": {"train": len(ds_tr), "val": len(ds_va), "test": len(ds_te)},
    }