import torch
import torch.nn as nn
import numpy as np
from sklearn.decomposition import PCA
from .base_defense import BaseDefense


class SSDefense(BaseDefense):
    """
    تنفيذ دفاع SS (Spectral Signature)
    """

    def __init__(self, signature_threshold=0.9):
        super().__init__(
            defense_name="SS",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.signature_threshold = signature_threshold

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع Spectral Signature
        """
        print("Applying SS defense...")

        # كشف الباب الخلفي باستخدام Spectral Signature
        detection_results = self._detect_with_spectral_signature(model, train_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(detection_results)
        results['defense_method'] = 'SS'

        return results

    def _detect_with_spectral_signature(self, model, data_loader):
        """
        كشف الباب الخلفي باستخدام Spectral Signature
        """
        model.eval()
        features = []
        labels = []

        # استخراج الميزات من النموذج
        with torch.no_grad():
            for data, target in data_loader:
                # الحصول على الميزات من الطبقة قبل الأخيرة
                features_output = self._get_penultimate_features(model, data)
                features.extend(features_output.cpu().numpy())
                labels.extend(target.cpu().numpy())

        features = np.array(features)
        labels = np.array(labels)

        # تطبيق PCA للكشف عن التواقيع الطيفية
        pca = PCA(n_components=2)
        reduced_features = pca.fit_transform(features)

        # تحليل المكونات الرئيسية للكشف عن الشذوذ
        explained_variance = pca.explained_variance_ratio_
        total_variance = np.sum(explained_variance)

        # افترضنا أن الباب الخلفي يظهر كشذوذ في المساحة الطيفية
        anomaly_detected = total_variance > self.signature_threshold

        return {
            'explained_variance': total_variance,
            'anomaly_detected': anomaly_detected,
            'detection_confidence': min(1.0, total_variance / self.signature_threshold)
        }

    def _get_penultimate_features(self, model, data):
        """
        الحصول على الميزات من الطبقة قبل الأخيرة
        """
        # تنفيذ مبسط - في الواقع سيتم استخراج الميزات من الطبقة المناسبة
        with torch.no_grad():
            features = model(data)
        return features