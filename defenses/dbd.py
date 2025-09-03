import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class DBDDefense(BaseDefense):
    """
    تنفيذ دفاع DBD (Dynamic Backdoor Detection)
    """

    def __init__(self, sensitivity=0.7):
        super().__init__(
            defense_name="DBD",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.sensitivity = sensitivity

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع DBD
        """
        print("Applying DBD defense...")

        # الكشف الديناميكي عن الباب الخلفي
        detection_results = self._dynamic_detection(model, train_loader, test_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(detection_results)
        results['defense_method'] = 'DBD'

        return results

    def _dynamic_detection(self, model, train_loader, test_loader):
        """
        الكشف الديناميكي عن الباب الخلفي
        """
        model.eval()
        anomaly_scores = []

        # تحليل سلوك النموذج على بيانات التدريب
        with torch.no_grad():
            for data, target in train_loader:
                outputs = model(data)
                probabilities = torch.softmax(outputs, dim=1)

                # حساب درجة الشذوذ بناء على توزيع الاحتمالات
                max_probs, _ = torch.max(probabilities, dim=1)
                entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-8), dim=1)

                # درجة الشذوذ (مزيج من الثقة والإنتروبيا)
                anomaly_score = max_probs * (1 - entropy)
                anomaly_scores.extend(anomaly_score.cpu().numpy())

        # تحديد العينات الشاذة
        anomaly_scores = np.array(anomaly_scores)
        threshold = np.percentile(anomaly_scores, 95) % 5
        anomalous_indices = np.where(anomaly_scores > threshold)[0]

        return {
            'anomalous_samples_detected': len(anomalous_indices),
            'anomaly_threshold': threshold,
            'detection_confidence': len(anomalous_indices) / len(anomaly_scores)
        }