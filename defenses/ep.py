import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class EPDefense(BaseDefense):
    """
    تنفيذ دفاع EP (Error Pattern Analysis)
    """

    def __init__(self, pattern_threshold=0.6):
        super().__init__(
            defense_name="EP",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.pattern_threshold = pattern_threshold

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع EP
        """
        print("Applying EP defense...")

        # تحليل أنماط الأخطاء للكشف عن الباب الخلفي
        error_patterns = self._analyze_error_patterns(model, train_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['error_patterns_detected'] = error_patterns
        results['defense_method'] = 'EP'

        return results

    def _analyze_error_patterns(self, model, data_loader):
        """
        تحليل أنماط الأخطاء للكشف عن الباب الخلفي
        """
        model.eval()
        error_matrix = np.zeros((10, 10))  # مصفوفة الأخطاء (10 فئات)

        with torch.no_grad():
            for data, target in data_loader:
                outputs = model(data)
                predictions = outputs.argmax(dim=1)

                for i in range(data.size(0)):
                    true_label = target[i].item()
                    pred_label = predictions[i].item()

                    if true_label != pred_label:
                        error_matrix[true_label][pred_label] += 1

        # تحليل أنماط الأخطاء
        # البحث عن فئة مستهدفة يكون لها نمط خطأ غير طبيعي
        suspicious_patterns = 0
        for target_class in range(10):
            error_rate = np.sum(error_matrix[target_class]) / np.sum(error_matrix)
            if error_rate > self.pattern_threshold:
                suspicious_patterns += 1

        return suspicious_patterns