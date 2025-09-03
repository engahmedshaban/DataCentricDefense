import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class BNPDefense(BaseDefense):
    """
    تنفيذ دفاع BNP (Bayesian Noise Perturbation)
    """

    def __init__(self, noise_variance=0.05):
        super().__init__(
            defense_name="BNP",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3", "ConvNeXT_tiny", "ViT_B_16"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB", "Tiny ImageNet"]
        )
        self.noise_variance = noise_variance

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع BNP
        """
        print("Applying BNP defense...")

        # تطبيق اضطرابات Bayesian
        bayesian_loader = self._apply_bayesian_perturbation(train_loader)

        # تدريب النموذج مع الاضطرابات
        self._train_with_bayesian_noise(model, bayesian_loader, test_loader, epochs=10, lr=0.01)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'BNP'
        results['noise_variance'] = self.noise_variance

        return results

    def _apply_bayesian_perturbation(self, data_loader):
        """
        تطبيق اضطرابات Bayesian على البيانات
        """
        perturbed_data = []
        perturbed_targets = []

        for data, target in data_loader:
            # إضافة ضوضاء Bayesian (Gaussian مع تباين متحكم فيه)
            noise = torch.randn_like(data) * self.noise_variance
            bayesian_data = data + noise

            # قص القيم إلى المدى المسموح
            bayesian_data = torch.clamp(bayesian_data, 0, 1)

            perturbed_data.append(bayesian_data)
            perturbed_targets.append(target)

        return list(zip(perturbed_data, perturbed_targets))