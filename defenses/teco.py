import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class TECODefense(BaseDefense):
    """
    تنفيذ دفاع TeCo (Temporal Consistency)
    """

    def __init__(self, consistency_threshold=0.8):
        super().__init__(
            defense_name="TeCo",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.consistency_threshold = consistency_threshold

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع TeCo
        """
        print("Applying TeCo defense...")

        # تحليل الاتساق الزمني للكشف عن الباب الخلفي
        consistency_analysis = self._temporal_consistency_analysis(model, poisoned_test_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(consistency_analysis)
        results['defense_method'] = 'TeCo'

        return results

    def _temporal_consistency_analysis(self, model, data_loader):
        """
        تحليل الاتساق الزمني للكشف عن الباب الخلفي
        """
        model.eval()
        consistency_scores = []

        with torch.no_grad():
            for data, target in data_loader:
                # اختبار الاتساق عبر وقت معالجة مختلف
                consistency = self._test_temporal_consistency(model, data)
                consistency_scores.append(consistency)

        avg_consistency = np.mean(consistency_scores)

        # البيانات المسممة عادةً ما تكون أقل اتصاقاً زمنياً
        backdoor_detected = avg_consistency < self.consistency_threshold

        return {
            'avg_temporal_consistency': avg_consistency,
            'backdoor_detected': backdoor_detected,
            'consistency_confidence': 1 - min(1.0, avg_consistency / self.consistency_threshold)
        }

    def _test_temporal_consistency(self, model, data):
        """
        اختبار الاتساق الزمني
        """
        # محاكاة لاختبار الاتساق الزمني
        # في الواقع، سيتم اختبار النموذج تحت ظروف مختلفة

        # التنبؤ الأساسي
        output1 = model(data)
        pred1 = output1.argmax(dim=1)

        # إضافة اضطراب زمني بسيط
        perturbed_data = data + torch.randn_like(data) * 0.01
        output2 = model(perturbed_data)
        pred2 = output2.argmax(dim=1)

        # حساب الاتساق
        consistency = (pred1 == pred2).float().mean().item()
        return consistency