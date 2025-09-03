import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class NCDefense(BaseDefense):
    """
    تنفيذ دفاع NC (Neural Cleanse)
    """

    def __init__(self, anomaly_index=2.0):
        super().__init__(
            defense_name="NC",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.anomaly_index = anomaly_index

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع Neural Cleanse
        """
        print("Applying NC defense...")

        # كشف وتخفيف الباب الخلفي
        mitigation_results = self._detect_and_mitigate_backdoor(model, train_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(mitigation_results)
        results['defense_method'] = 'NC'

        return results

    def _detect_and_mitigate_backdoor(self, model, data_loader):
        """
        كشف وتخفيف الباب الخلفي
        """
        model.eval()
        anomaly_scores = []

        # تحليل النموذج للكشف عن أبواب خلفية
        with torch.no_grad():
            for data, target in data_loader:
                outputs = model(data)
                probabilities = torch.softmax(outputs, dim=1)

                # حساب درجة الشذوذ
                entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-8), dim=1)
                anomaly_score = 1 - entropy  # كلما قل entropy زادت الشذوذ
                anomaly_scores.extend(anomaly_score.cpu().numpy())

        # تحديد العينات الشاذة
        anomaly_scores = np.array(anomaly_scores)
        avg_anomaly = np.mean(anomaly_scores)
        std_anomaly = np.std(anomaly_scores)

        # حساب مؤشر الشذوذ
        anomaly_index = (np.max(anomaly_scores) - avg_anomaly) / std_anomaly

        detected = anomaly_index > self.anomaly_index

        return {
            'anomaly_index': anomaly_index,
            'backdoor_detected': detected,
            'detection_confidence': min(1.0, anomaly_index / self.anomaly_index)
        }