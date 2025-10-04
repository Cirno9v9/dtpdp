import torch
import torchvision
from torch.utils import data
import os
import torchvision.transforms as transforms
from torchtoolbox.transform import Cutout

def load_cifar10(data_dir: str, b: int = 1, j: int = 4):
    """
    加载cifar10数据集，返回train和test的loader
    """
    # 如果路径有问题，请自己检查路径位置，这里不写自动创建路径主要是为了让使用者清楚自己数据集的存放位置
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f'路径 "{os.path.abspath(data_dir)}" 不存在')
    
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        Cutout(),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        # transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        # transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=True,
        transform=transform_train,
        download=True
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        transform=transform_test,
        download=True
    )

    train_data_loader = data.DataLoader(
        dataset=train_dataset,
        batch_size=b,
        shuffle=True,
        drop_last=True,
        num_workers=j,
        pin_memory=True
    )
    test_data_loader = data.DataLoader(
        dataset=test_dataset,
        batch_size=b,
        shuffle=False,
        drop_last=False,
        num_workers=j,
        pin_memory=True
    )
    return train_data_loader, test_data_loader