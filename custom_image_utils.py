import torch
from PIL import Image
import numpy as np
from torchvision import transforms
import os


class CustomImageProcessor:
    """معالج للصور المخصصة"""

    def __init__(self, target_size=(32, 32)):
        self.target_size = target_size
        self.transform = transforms.Compose([
            transforms.Resize(target_size),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def load_and_preprocess_image(self, image_path):
        """تحميل وتجهيز صورة"""
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image)
            return image_tensor
        except Exception as e:
            print(f"خطأ في تحميل الصورة: {e}")
            return None

    def create_custom_dataset(self, image_folder, num_classes=10):
        """إنشاء مجموعة بيانات مخصصة من مجلد"""
        dataset = []
        class_labels = {}

        if not os.path.exists(image_folder):
            print(f"المجلد {image_folder} غير موجود")
            return [], {}

        # افترض أن كل مجلد فرعي يمثل فئة
        for class_idx, class_name in enumerate(sorted(os.listdir(image_folder))):
            class_path = os.path.join(image_folder, class_name)
            if os.path.isdir(class_path):
                class_labels[class_idx] = class_name

                for img_file in os.listdir(class_path):
                    if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(class_path, img_file)
                        img_tensor = self.load_and_preprocess_image(img_path)
                        if img_tensor is not None:
                            dataset.append((img_tensor, class_idx))

        return dataset, class_labels

    def save_processed_image(self, image_tensor, save_path):
        """حفظ الصورة المعالجة"""
        # تحويل Tensor إلى PIL Image
        image = transforms.ToPILImage()(image_tensor.cpu())
        image.save(save_path)
        print(f"تم حفظ الصورة: {save_path}")


# دالة مساعدة لتحميل صورة واحدة
def load_single_image(image_path, target_size=(32, 32)):
    """تحميل صورة واحدة"""
    processor = CustomImageProcessor(target_size)
    return processor.load_and_preprocess_image(image_path)