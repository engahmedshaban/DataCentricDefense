import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class SCANDefense(BaseDefense):
    """
    تنفيذ دفاع SCAN (Spectral Clustering Analysis)
    """

    def __init__(self, cluster_threshold=0.8):
        super().__init__(
            defense_name="SCAN",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.cluster_threshold = cluster_threshold

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع SCAN
        """
        print("Applying SCAN defense...")

        # التحليل العنقودي الطيفي للكشف عن الباب الخلفي
        cluster_analysis = self._spectral_clustering_analysis(model, train_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(cluster_analysis)
        results['defense_method'] = 'SCAN'

        return results

    def _spectral_clustering_analysis(self, model, data_loader):
        """
        التحليل العنقودي الطيفي للكشف عن الباب الخلفي
        """
        model.eval()
        features = []

        # استخراج الميزات
        with torch.no_grad():
            for data, _ in data_loader:
                features_output = self._get_features(model, data)
                features.extend(features_output.cpu().numpy())

        features = np.array(features)

        # تطبيق التحليل العنقودي الطيفي (مبسط)
        from sklearn.cluster import SpectralClustering

        # افترضنا وجود عنقودين (نظيف ومسمم)
        spectral = SpectralClustering(n_clusters=2, random_state=42)
        clusters = spectral.fit_predict(features)

        # تحليل العناقيد
        cluster_sizes = [np.sum(clusters == 0), np.sum(clusters == 1)]
        main_cluster_ratio = max(cluster_sizes) / len(clusters)

        # إذا كان أحد العناقيد كبير جداً مقارنة بالآخر، قد يكون هناك شذوذ
        anomaly_detected = main_cluster_ratio > self.cluster_threshold

        return {
            'cluster_sizes': cluster_sizes,
            'main_cluster_ratio': main_cluster_ratio,
            'clustering_anomaly_detected': anomaly_detected,
            'cluster_quality': main_cluster_ratio
        }

    def _get_features(self, model, data):
        """
        الحصول على الميزات من النموذج
        """
        # تنفيذ مبسط لاستخراج الميزات
        with torch.no_grad():
            features = model(data)
        return features