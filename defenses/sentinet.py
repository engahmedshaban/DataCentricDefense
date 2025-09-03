import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class SentiNetDefense(BaseDefense):
    """
    تنفيذ دفاع SentiNet
    """

    def __init__(self, sensitivity=0.7):
        super().__init__(
            defense_name="SentiNet",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.sensitivity = sensitivity

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع SentiNet
        """
        print("Applying SentiNet defense...")

        # الكشف الحساس عن الباب الخلفي
        sensitivity_analysis = self._sensitive_detection(model, poisoned_test_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(sensitivity_analysis)
        results['defense_method'] = 'SentiNet'

        return results

    def _sensitive_detection(self, model, data_loader):
        """
        الكشف الحساس عن الباب الخلفي
        """
        model.eval()
        sensitivity_scores = []

        with torch.no_grad():
            for data, target in data_loader:
                # إضافة اضطرابات حساسة
                perturbations = self._generate_sensitive_perturbations(data)

                # اختبار الحساسية
                original_output = model(data)
                perturbed_output = model(data + perturbations)

                # حساب درجة الحساسية
                sensitivity = self._calculate_sensitivity(original_output, perturbed_output)
                sensitivity_scores.extend(sensitivity.cpu().numpy())

        avg_sensitivity = np.mean(sensitivity_scores)

        # البيانات المسممة عادةً ما تكون أكثر حساسية للاضطرابات
        backdoor_detected = avg_sensitivity > self.sensitivity

        return {
            'avg_sensitivity': avg_sensitivity,
            'backdoor_detected': backdoor_detected,
            'sensitivity_confidence': min(1.0, avg_sensitivity / self.sensitivity)
        }

    def _generate_sensitive_perturbations(self, data):
        """
        توليد اضطرابات حساسة
        """
        # اضطرابات توجهية نحو زيادة الحساسية
        perturbations = torch.randn_like(data) * 0.05
        return perturbations

    def _calculate_sensitivity(self, original_output, perturbed_output):
        """
        حساب الحساسية
        """
        # حساب التغير في التنبؤات
        original_pred = original_output.argmax(dim=1)
        perturbed_pred = perturbed_output.argmax(dim=1)

        # درجة الحساسية (نسبة التغير)
        sensitivity = (original_pred != perturbed_pred).float()
        return sensitivity