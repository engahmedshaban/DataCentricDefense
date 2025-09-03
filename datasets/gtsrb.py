import torch
from torch.utils.data import Dataset
from torchvision import transforms, datasets
import os
from typing import Optional, Callable, Any
from PIL import Image
import pandas as pd
import numpy as np


class GTSRBDataset(Dataset):
    """
    مجموعة بيانات GTSRB (German Traffic Sign Recognition Benchmark)
    """

    def __init__(self,
                 train: bool = True,
                 data_dir: str = './data',
                 augmentation: bool = True,
                 transform: Optional[Callable] = None,
                 download: bool = True,
                 **kwargs):
        """
        Initialize GTSRB dataset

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
        self.data_dir = os.path.join(data_dir, 'GTSRB')

        # تحديد التحويلات
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transform()

        # تحميل البيانات
        self.image_paths = []
        self.labels = []

        if train:
            self._load_training_data()
        else:
            self._load_test_data()

        # فئات إشارات المرور
        self.classes = [
            'Speed limit (20km/h)', 'Speed limit (30km/h)', 'Speed limit (50km/h)',
            'Speed limit (60km/h)', 'Speed limit (70km/h)', 'Speed limit (80km/h)',
            'End of speed limit (80km/h)', 'Speed limit (100km/h)', 'Speed limit (120km/h)',
            'No passing', 'No passing for vehicles over 3.5 metric tons',
            'Right-of-way at the next intersection', 'Priority road', 'Yield',
            'Stop', 'No vehicles', 'Vehicles over 3.5 metric tons prohibited',
            'No entry', 'General caution', 'Dangerous curve to the left',
            'Dangerous curve to the right', 'Double curve', 'Bumpy road',
            'Slippery road', 'Road narrows on the right', 'Road work',
            'Traffic signals', 'Pedestrians', 'Children crossing',
            'Bicycles crossing', 'Beware of ice/snow', 'Wild animals crossing',
            'End of all speed and passing limits', 'Turn right ahead',
            'Turn left ahead', 'Ahead only', 'Go straight or right',
            'Go straight or left', 'Keep right', 'Keep left', 'Roundabout mandatory',
            'End of no passing', 'End of no passing by vehicles over 3.5 metric tons'
        ]

    def _load_training_data(self):
        """تحميل بيانات التدريب"""
        train_dir = os.path.join(self.data_dir, 'Train')

        for class_dir in os.listdir(train_dir):
            class_path = os.path.join(train_dir, class_dir)
            if not os.path.isdir(class_path):
                continue

            # قراءة ملف annotations
            annotations_file = os.path.join(class_path, f'GT-{class_dir}.csv')
            annotations = pd.read_csv(annotations_file, delimiter=';')

            for _, row in annotations.iterrows():
                image_path = os.path.join(class_path, row['Filename'])
                self.image_paths.append(image_path)
                self.labels.append(int(row['ClassId']))

    def _load_test_data(self):
        """تحميل بيانات الاختبار"""
        test_dir = os.path.join(self.data_dir, 'Test')
        annotations_file = os.path.join(test_dir, 'GT-final_test.csv')

        annotations = pd.read_csv(annotations_file, delimiter=';')

        for _, row in annotations.iterrows():
            image_path = os.path.join(test_dir, row['Filename'])
            self.image_paths.append(image_path)
            self.labels.append(int(row['ClassId']))

    def _get_default_transform(self) -> transforms.Compose:
        """الحصول على التحويلات الافتراضية"""
        if self.train and self.augmentation:
            return transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.RandomRotation(10),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
            ])
        else:
            return transforms.Compose([
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize((0.3337, 0.3064, 0.3171), (0.2672, 0.2564, 0.2629))
            ])

    def __len__(self) -> int:
        """عدد العينات في مجموعة البيانات"""
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Any:
        """الحصول على عينة بالرقم الفهرسي"""
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        # تحميل الصورة
        image = Image.open(image_path)

        if self.transform:
            image = self.transform(image)

        return image, label

    def get_class_distribution(self) -> dict:
        """الحصول على توزيع الفئات"""
        from collections import Counter
        return dict(Counter(self.labels))

    def download_dataset(self):
        """تنزيل مجموعة بيانات GTSRB"""
        # في التنفيذ الحقيقي، سيتم تنزيل البيانات من الموقع الرسمي
        # هذا مجرد تنفيذ بديل
        print("Please download GTSRB dataset from: https://benchmark.ini.rub.de/gtsrb_dataset.html")
        print(f"Extract the dataset to: {self.data_dir}")