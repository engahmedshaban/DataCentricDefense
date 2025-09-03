import torch
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List, Tuple, Any, Optional
import os


class DatasetLoader:
    """
    محمل مركزي لمجموعات البيانات المدعومة
    """

    @staticmethod
    def load_dataset(dataset_name: str,
                     train: bool = True,
                     batch_size: int = 128,
                     data_dir: str = './data',
                     **kwargs) -> DataLoader:
        """
        تحميل مجموعة البيانات

        Args:
            dataset_name: اسم مجموعة البيانات
            train: بيانات تدريب أو اختبار
            batch_size: حجم الدفعة
            data_dir: مجلد البيانات
            **kwargs: إعدادات إضافية

        Returns:
            DataLoader لمجموعة البيانات
        """
        dataset_name = dataset_name.lower().replace('-', '').replace('_', '')

        if dataset_name == "cifar10":
            from .cifar import CIFAR10Dataset
            dataset = CIFAR10Dataset(train=train, data_dir=data_dir, **kwargs)
        elif dataset_name == "cifar100":
            from .cifar import CIFAR100Dataset
            dataset = CIFAR100Dataset(train=train, data_dir=data_dir, **kwargs)
        elif dataset_name == "gtsrb":
            from .gtsrb import GTSRBDataset
            dataset = GTSRBDataset(train=train, data_dir=data_dir, **kwargs)
        elif dataset_name == "tinyimagenet":
            from .tiny_imagenet import TinyImageNetDataset
            dataset = TinyImageNetDataset(train=train, data_dir=data_dir, **kwargs)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train,
            num_workers=kwargs.get('num_workers', 4),
            pin_memory=kwargs.get('pin_memory', True)
        )

    @staticmethod
    def get_supported_datasets() -> List[str]:
        """الحصول على قائمة مجموعات البيانات المدعومة"""
        return ["CIFAR-10", "CIFAR-100", "GTSRB", "Tiny ImageNet"]

    @staticmethod
    def get_dataset_info(dataset_name: str) -> Dict[str, Any]:
        """الحصول على معلومات عن مجموعة البيانات"""
        dataset_name = dataset_name.lower().replace('-', '').replace('_', '')

        info = {
            'classes': 0,
            'image_size': (0, 0),
            'train_samples': 0,
            'test_samples': 0,
            'channels': 3,
            'year': 'N/A',
            'description': 'N/A'
        }

        if dataset_name == "cifar10":
            info.update({
                'classes': 10,
                'image_size': (32, 32),
                'train_samples': 50000,
                'test_samples': 10000,
                'year': '2009',
                'description': '10-class image classification dataset'
            })
        elif dataset_name == "cifar100":
            info.update({
                'classes': 100,
                'image_size': (32, 32),
                'train_samples': 50000,
                'test_samples': 10000,
                'year': '2009',
                'description': '100-class image classification dataset'
            })
        elif dataset_name == "gtsrb":
            info.update({
                'classes': 43,
                'image_size': (32, 32),
                'train_samples': 39209,
                'test_samples': 12630,
                'year': '2011',
                'description': 'German Traffic Sign Recognition Benchmark'
            })
        elif dataset_name == "tinyimagenet":
            info.update({
                'classes': 200,
                'image_size': (64, 64),
                'train_samples': 100000,
                'test_samples': 10000,
                'year': '2015',
                'description': 'Subset of ImageNet with 200 classes'
            })

        return info


class DatasetFactory:
    """
    مصنع لإنشاء مجموعات البيانات مع تحويلات مخصصة
    """

    @staticmethod
    def create_dataset(dataset_name: str,
                       train: bool = True,
                       data_dir: str = './data',
                       augmentation: bool = True,
                       **kwargs) -> Dataset:
        """
        إنشاء مجموعة بيانات مع تحويلات مخصصة

        Args:
            dataset_name: اسم مجموعة البيانات
            train: بيانات تدريب أو اختبار
            data_dir: مجلد البيانات
            augmentation: تطبيق زيادة البيانات (للتتدريب)
            **kwargs: إعدادات إضافية

        Returns:
            مجموعة البيانات المطلوبة
        """
        dataset_name = dataset_name.lower().replace('-', '').replace('_', '')

        if dataset_name == "cifar10":
            from .cifar import CIFAR10Dataset
            return CIFAR10Dataset(
                train=train,
                data_dir=data_dir,
                augmentation=augmentation,
                **kwargs
            )
        elif dataset_name == "cifar100":
            from .cifar import CIFAR100Dataset
            return CIFAR100Dataset(
                train=train,
                data_dir=data_dir,
                augmentation=augmentation,
                **kwargs
            )
        elif dataset_name == "gtsrb":
            from .gtsrb import GTSRBDataset
            return GTSRBDataset(
                train=train,
                data_dir=data_dir,
                augmentation=augmentation,
                **kwargs
            )
        elif dataset_name == "tinyimagenet":
            from .tiny_imagenet import TinyImageNetDataset
            return TinyImageNetDataset(
                train=train,
                data_dir=data_dir,
                augmentation=augmentation,
                **kwargs
            )
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

    @staticmethod
    def get_default_transform(dataset_name: str, train: bool = True) -> Any:
        """
        الحصول على التحويلات الافتراضية لمجموعة البيانات
        """
        from torchvision import transforms

        dataset_name = dataset_name.lower().replace('-', '').replace('_', '')

        if dataset_name in ["cifar10", "cifar100"]:
            if train:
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

        elif dataset_name == "gtsrb":
            return transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
            ])

        elif dataset_name == "tinyimagenet":
            if train:
                return transforms.Compose([
                    transforms.RandomResizedCrop(64),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262))
                ])
            else:
                return transforms.Compose([
                    transforms.Resize(64),
                    transforms.CenterCrop(64),
                    transforms.ToTensor(),
                    transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262))
                ])

        else:
            # التحويلات الافتراضية
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])