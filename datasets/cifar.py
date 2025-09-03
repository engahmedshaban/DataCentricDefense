import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms
import os
from typing import Optional, Callable, Any


class CIFAR10Dataset(Dataset):
    """
    مجموعة بيانات CIFAR-10 مع تحويلات مخصصة
    """

    def __init__(self,
                 train: bool = True,
                 data_dir: str = './data',
                 augmentation: bool = True,
                 transform: Optional[Callable] = None,
                 download: bool = True,
                 **kwargs):
        """
        Initialize CIFAR-10 dataset

        Args:
            train: بيانات تدريب أو اختبار
            data_dir: مجلد البيانات
            augmentation: تطبيق زيادة البيانات
            transform: تحويلات مخصصة
            download: تنزيل البيانات إذا لم تكن موجودة
        """
        self.train = train
        self.data_dir = data_dir
        self.augmentation = augmentation
        self.download = download

        # تحديد التحويلات
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transform()

        # تحميل البيانات
        self.dataset = datasets.CIFAR10(
            root=data_dir,
            train=train,
            download=download,
            transform=self.transform
        )

        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx

    def _get_default_transform(self) -> transforms.Compose:
        """الحصول على التحويلات الافتراضية"""
        if self.train and self.augmentation:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])
        else:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
            ])

    def __len__(self) -> int:
        """عدد العينات في مجموعة البيانات"""
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Any:
        """الحصول على عينة بالرقم الفهرسي"""
        return self.dataset[idx]

    def get_class_distribution(self) -> dict:
        """الحصول على توزيع الفئات"""
        from collections import Counter
        labels = [label for _, label in self.dataset]
        return dict(Counter(labels))

    def visualize_samples(self, num_samples: int = 9):
        """تصور عينات من البيانات"""
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(3, 3, figsize=(10, 10))
        indices = torch.randperm(len(self))[:num_samples]

        for i, idx in enumerate(indices):
            image, label = self[idx]
            ax = axes[i // 3, i % 3]

            # تحويل من Tensor إلى numpy للعرض
            image = image.numpy().transpose((1, 2, 0))
            image = image * np.array([0.2023, 0.1994, 0.2010]) + np.array([0.4914, 0.4822, 0.4465])
            image = np.clip(image, 0, 1)

            ax.imshow(image)
            ax.set_title(f'Label: {self.classes[label]}')
            ax.axis('off')

        plt.tight_layout()
        return fig


class CIFAR100Dataset(Dataset):
    """
    مجموعة بيانات CIFAR-100 مع تحويلات مخصصة
    """

    def __init__(self,
                 train: bool = True,
                 data_dir: str = './data',
                 augmentation: bool = True,
                 transform: Optional[Callable] = None,
                 download: bool = True,
                 **kwargs):
        """
        Initialize CIFAR-100 dataset

        Args:
            train: بيانات تدريب أو اختبار
            data_dir: مجلد البيانات
            augmentation: تطبيق زيادة البيانات
            transform: تحويلات مخصصة
            download: تنزيل البيانات إذا لم تكن موجودة
        """
        self.train = train
        self.data_dir = data_dir
        self.augmentation = augmentation
        self.download = download

        # تحديد التحويلات
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transform()

        # تحميل البيانات
        self.dataset = datasets.CIFAR100(
            root=data_dir,
            train=train,
            download=download,
            transform=self.transform
        )

        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx

    def _get_default_transform(self) -> transforms.Compose:
        """الحصول على التحويلات الافتراضية"""
        if self.train and self.augmentation:
            return transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
            ])
        else:
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
            ])

    def __len__(self) -> int:
        """عدد العينات في مجموعة البيانات"""
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Any:
        """الحصول على عينة بالرقم الفهرسي"""
        return self.dataset[idx]

    def get_class_distribution(self) -> dict:
        """الحصول على توزيع الفئات"""
        from collections import Counter
        labels = [label for _, label in self.dataset]
        return dict(Counter(labels))