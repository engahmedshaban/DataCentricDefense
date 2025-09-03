import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class DBRDefense(BaseDefense):
    """
    تنفيذ دفاع D-BR (Decision Boundary Analysis)
    """

    def __init__(self, perturbation_size=0.01):
        super().__init__(
            defense_name="D-BR",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.perturbation_size = perturbation_size

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع D-BR
        """
        print("Applying D-BR defense...")

        # تحليل حدود القرار للكشف عن العينات المسممة
        poisoned_indices = self._analyze_decision_boundary(model, train_loader)

        # إزالة العينات المسممة
        cleaned_loader = self._remove_poisoned_samples(train_loader, poisoned_indices)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'D-BR'
        results['samples_analyzed'] = len(poisoned_indices)

        return results

    def _analyze_decision_boundary(self, model, data_loader):
        """
        تحليل حدود القرار للكشف عن العينات المسممة
        """
        model.eval()
        suspicious_indices = []

        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(data_loader):
                # إضافة اضطرابات صغيرة
                perturbations = torch.randn_like(data) * self.perturbation_size
                perturbed_data = data + perturbations

                # الحصول على تنبؤات للبيانات الأصلية والمضطربة
                original_outputs = model(data)
                perturbed_outputs = model(perturbed_data)

                original_pred = original_outputs.argmax(dim=1)
                perturbed_pred = perturbed_outputs.argmax(dim=1)

                for i in range(data.size(0)):
                    # إذا كانت التوقعات مختلفة مع اضطراب صغير، قد تكون العينة مسممة
                    if original_pred[i] != perturbed_pred[i]:
                        global_idx = batch_idx * data_loader.batch_size + i
                        suspicious_indices.append(global_idx)

        return suspicious_indices