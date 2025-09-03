import torch
from torch.utils.data import Dataset
from torchvision import transforms
import os
from typing import Optional, Callable, Any
from PIL import Image
import numpy as np


class TinyImageNetDataset(Dataset):
    """
    مجموعة بيانات Tiny ImageNet (200 class)
    """

    def __init__(self,
                 train: bool = True,
                 data_dir: str = './data',
                 augmentation: bool = True,
                 transform: Optional[Callable] = None,
                 download: bool = True,
                 **kwargs):
        """
        Initialize Tiny ImageNet dataset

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
        self.data_dir = os.path.join(data_dir, 'tiny-imagenet-200')

        # تحديد التحويلات
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transform()

        # تحميل البيانات
        self.image_paths = []
        self.labels = []
        self.classes = []
        self.class_to_idx = {}

        if train:
            self._load_training_data()
        else:
            self._load_validation_data()

    def _load_training_data(self):
        """تحميل بيانات التدريب"""
        train_dir = os.path.join(self.data_dir, 'train')

        # الحصول على قائمة الفئات
        class_dirs = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
        class_dirs.sort()

        self.classes = class_dirs
        self.class_to_idx = {cls: i for i, cls in enumerate(class_dirs)}

        # تحميل صور التدريب
        for class_idx, class_dir in enumerate(class_dirs):
            class_path = os.path.join(train_dir, class_dir, 'images')

            for image_file in os.listdir(class_path):
                if image_file.endswith('.JPEG'):
                    image_path = os.path.join(class_path, image_file)
                    self.image_paths.append(image_path)
                    self.labels.append(class_idx)

    def _load_validation_data(self):
        """تحميل بيانات التحقق"""
        val_dir = os.path.join(self.data_dir, 'val')
        annotations_file = os.path.join(val_dir, 'val_annotations.txt')

        # تحميل الفئات
        wnids_file = os.path.join(self.data_dir, 'wnids.txt')
        with open(wnids_file, 'r') as f:
            self.classes = [line.strip() for line in f.readlines()]

        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

        # تحميل annotations
        with open(annotations_file, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                image_file = parts[0]
                class_name = parts[1]

                if class_name in self.class_to_idx:
                    image_path = os.path.join(val_dir, 'images', image_file)
                    self.image_paths.append(image_path)
                    self.labels.append(self.class_to_idx[class_name])

    def _get_default_transform(self) -> transforms.Compose:
        """الحصول على التحويلات الافتراضية"""
        if self.train and self.augmentation:
            return transforms.Compose([
                transforms.RandomResizedCrop(64),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.RandomRotation(10),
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

    def __len__(self) -> int:
        """عدد العينات في مجموعة البيانات"""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Any:
        """الحصول على عينة بالرقم الفهرسي"""
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        # تحميل الصورة
        image = Image.open(image_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

    def get_class_distribution(self) -> dict:
        """الحصول على توزيع الفئات"""
        from collections import Counter
        return dict(Counter(self.labels))

    def download_dataset(self):
        """تنزيل مجموعة بيانات Tiny ImageNet"""
        # في التنفيذ الحقيقي، سيتم تنزيل البيانات من الموقع الرسمي
        print("Please download Tiny ImageNet dataset from: http://cs231n.stanford.edu/tiny-imagenet-200.zip")
        print(f"Extract the dataset to: {self.data_dir}")

    def get_class_names(self) -> list:
        """الحصول على أسماء الفئات من words.txt"""
        words_file = os.path.join(self.data_dir, 'words.txt')
        class_names = {}

        if os.path.exists(words_file):
            with open(words_file, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        class_id = parts[0]
                        class_name = parts[1]
                        class_names[class_id] = class_name

        # تحويل class IDs إلى أسماء
        return [class_names.get(cls, f"Class {i}") for i, cls in enumerate(self.classes)]