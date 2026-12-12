"""Datasets and transforms.

Two sources are supported:
  * "flowers102" - Oxford 102 Flowers, downloaded automatically by torchvision.
    Only 10 training images per class, which is exactly the situation where
    transfer learning beats training from scratch.
  * a folder in ImageFolder layout:  root/train/<class>/*.jpg, root/val/<class>/*.jpg
"""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transform(size: int = 224) -> transforms.Compose:
    # Augmentation only on the training set: random crops, flips and colour jitter
    # show the model new variations of the same few images each epoch.
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(size * 256 / 224)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_datasets(source: str, root: str = "data", size: int = 224):
    """Return (train, val, test, class_names). test may equal val for custom folders."""
    if source == "flowers102":
        kw = dict(root=root, download=True)
        train = datasets.Flowers102(split="train", transform=train_transform(size), **kw)
        val = datasets.Flowers102(split="val", transform=eval_transform(size), **kw)
        test = datasets.Flowers102(split="test", transform=eval_transform(size), **kw)
        classes = [f"class_{i}" for i in range(102)]
        return train, val, test, classes

    root_path = Path(source)
    train = datasets.ImageFolder(root_path / "train", transform=train_transform(size))
    val = datasets.ImageFolder(root_path / "val", transform=eval_transform(size))
    test_dir = root_path / "test"
    test = datasets.ImageFolder(test_dir, transform=eval_transform(size)) if test_dir.exists() else val
    return train, val, test, train.classes


def make_loader(ds, batch_size: int, shuffle: bool, workers: int = 2) -> DataLoader:
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=True)
