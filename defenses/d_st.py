import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class DSTDefense(BaseDefense):
    """
    تنفيذ دفاع D-ST (Data Sanitization Technique)
    """

    def __init__(self, sanitization_level=0.9):
        super().__init__(
            defense_name="D-ST",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3", "ConvNeXT_tiny", "ViT_B_16"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB", "Tiny ImageNet"]
        )
        self.sanitization_level = sanitization_level

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع D-ST
        """
        print("Applying D-ST defense...")

        # تطبيق تقنيات تعقيم البيانات
        sanitized_loader = self._sanitize_data(train_loader)

        # إعادة التدريب على البيانات المعقمة
        self._retrain_model(model, sanitized_loader, test_loader, epochs=10, lr=0.01)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'D-ST'
        results['sanitization_level'] = self.sanitization_level

        return results

    def _sanitize_data(self, data_loader):
        """
        تعقيم البيانات بإزالة التشوهات والمحفزات
        """
        sanitized_data = []
        sanitized_targets = []

        for data, target in data_loader:
            # تطبيق مرشح Gaussian للتقليل من المحفزات
            from torch.nn.functional import conv2d
            from torch import ones

            # إنشاء مرشح Gaussian
            gaussian_filter = ones(1, 1, 3, 3) / 9.0
            filtered_data = conv2d(data, gaussian_filter, padding=1)

            # المزج بين البيانات الأصلية والمصفاة
            sanitized = self.sanitization_level * filtered_data + (1 - self.sanitization_level) * data

            sanitized_data.append(sanitized)
            sanitized_targets.append(target)

        return list(zip(sanitized_data, sanitized_targets))