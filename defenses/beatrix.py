import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class BEATRIXDefense(BaseDefense):
    """
    تنفيذ دفاع BEATRIX
    """

    def __init__(self, behavior_threshold=0.75):
        super().__init__(
            defense_name="BEATRIX",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.behavior_threshold = behavior_threshold

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع BEATRIX
        """
        print("Applying BEATRIX defense...")

        # تحليل سلوك النموذج للكشف عن الباب الخلفي
        behavior_analysis = self._analyze_model_behavior(model, poisoned_test_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(behavior_analysis)
        results['defense_method'] = 'BEATRIX'

        return results

    def _analyze_model_behavior(self, model, data_loader):
        """
        تحليل سلوك النموذج للكشف عن الباب الخلفي
        """
        model.eval()
        behavior_patterns = []

        with torch.no_grad():
            for data, target in data_loader:
                outputs = model(data)
                probabilities = torch.softmax(outputs, dim=1)

                # تحليل أنماط السلوك
                max_probs, predictions = torch.max(probabilities, dim=1)

                # حساب معدل الثقة والاتساق
                avg_confidence = torch.mean(max_probs).item()
                consistency = (predictions == target).float().mean().item()

                behavior_patterns.append((avg_confidence, consistency))

        # تحليل أنماط السلوك الإجمالية
        avg_confidence = np.mean([p[0] for p in behavior_patterns])
        avg_consistency = np.mean([p[1] for p in behavior_patterns])

        # الكشف عن السلوك غير الطبيعي
        anomaly_detected = (avg_confidence > self.behavior_threshold and
                            avg_consistency < 0.5)  # ثقة عالية ولكن اتساق منخفض

        return {
            'avg_confidence': avg_confidence,
            'avg_consistency': avg_consistency,
            'behavior_anomaly_detected': anomaly_detected,
            'anomaly_score': avg_confidence * (1 - avg_consistency)
        }