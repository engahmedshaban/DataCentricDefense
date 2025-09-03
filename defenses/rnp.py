import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class RNPDefense(BaseDefense):
    """
    تنفيذ دفاع RNP (Robust Neural Pruning)
    """

    def __init__(self, pruning_rate=0.4, robustness_factor=0.3):
        super().__init__(
            defense_name="RNP",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.pruning_rate = pruning_rate
        self.robustness_factor = robustness_factor

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع RNP
        """
        print("Applying RNP defense...")

        # التقليم القوي للنموذج
        robust_model = self._robust_pruning(model, train_loader)

        # إعادة التدريب على النموذج المقلم
        self._retrain_robust_model(robust_model, train_loader, test_loader, epochs=5)

        results = self.validate_defense(robust_model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'RNP'
        results['pruning_rate'] = self.pruning_rate

        return results

    def _robust_pruning(self, model, data_loader):
        """
        التقليم القوي للنموذج
        """
        model.eval()

        # حساب أهمية الأوزان مع考慮 القوة
        importance_scores = self._calculate_robust_importance(model, data_loader)

        # تطبيق التقليم القوي
        pruned_model = self._apply_robust_pruning(model, importance_scores)

        return pruned_model

    def _calculate_robust_importance(self, model, data_loader):
        """
        حساب أهمية الأوزان مع考慮 القوة
        """
        importance = {}

        # تحليل الأوزان تحت ظروف مختلفة
        with torch.no_grad():
            for data, _ in data_loader:
                # إضافة اضطرابات لاختبار القوة
                perturbed_data = self._add_robustness_perturbation(data)

                # تمرير البيانات المضطربة
                _ = model(perturbed_data)

                # تحديث أهمية الأوزان (مبسط)
                for name, param in model.named_parameters():
                    if name not in importance:
                        importance[name] = torch.zeros_like(param)
                    importance[name] += param.grad if param.grad is not None else torch.zeros_like(param)

        return importance

    def _add_robustness_perturbation(self, data):
        """
        إضافة اضطرابات لاختبار قوة الأوزان
        """
        noise = torch.randn_like(data) * self.robustness_factor
        return data + noise