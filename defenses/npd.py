import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class NPDDefense(BaseDefense):
    """
    تنفيذ دفاع NPD (Noise Perturbation Defense)
    """

    def __init__(self, noise_intensity=0.1):
        super().__init__(
            defense_name="NPD",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3", "ConvNeXT_tiny", "ViT_B_16"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB", "Tiny ImageNet"]
        )
        self.noise_intensity = noise_intensity

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع NPD
        """
        print("Applying NPD defense...")

        # تطبيق الاضطرابات الصوتية للكشف عن الباب الخلفي
        detection_results = self._apply_noise_perturbation(model, poisoned_test_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(detection_results)
        results['defense_method'] = 'NPD'

        return results

    def _apply_noise_perturbation(self, model, data_loader):
        """
        تطبيق الاضطرابات الصوتية للكشف عن الباب الخلفي
        """
        model.eval()
        consistency_scores = []

        with torch.no_grad():
            for data, target in data_loader:
                # إضافة ضوضاء
                noise = torch.randn_like(data) * self.noise_intensity
                noisy_data = data + noise

                # الحصول على التنبؤات للبيانات الأصلية والمضطربة
                original_pred = model(data).argmax(dim=1)
                noisy_pred = model(noisy_data).argmax(dim=1)

                # حساب درجة الاتساق
                consistency = (original_pred == noisy_pred).float().mean().item()
                consistency_scores.append(consistency)

        avg_consistency = np.mean(consistency_scores)

        # البيانات المسممة عادةً ما تكون أقل اتساقاً مع الاضطرابات
        backdoor_detected = avg_consistency < 0.8

        return {
            'consistency_score': avg_consistency,
            'backdoor_detected': backdoor_detected,
            'detection_confidence': 1 - avg_consistency
        }