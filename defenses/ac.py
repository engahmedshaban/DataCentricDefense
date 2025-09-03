import torch
import torch.nn as nn
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from .base_defense import BaseDefense


class ACDefense(BaseDefense):
    """
    تنفيذ دفاع AC (Activation Clustering)
    """

    def __init__(self, n_clusters=2):
        super().__init__(
            defense_name="AC",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.n_clusters = n_clusters

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع Activation Clustering
        """
        print("Applying AC defense...")

        # استخراج التفعيلات من الطبقة الأخيرة
        activations, labels = self._extract_activations(model, train_loader)

        # تطبيق clustering على التفعيلات
        clusters = self._cluster_activations(activations)

        # تحديد العنقود المسمم
        poisoned_cluster = self._identify_poisoned_cluster(clusters, labels)

        # إزالة العينات المسممة
        cleaned_loader = self._clean_dataset(train_loader, clusters, poisoned_cluster)

        # إعادة التدريب إذا لزم الأمر
        if self.requires_training:
            self._retrain_model(model, cleaned_loader, test_loader, epochs=5, lr=0.001)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'AC'
        results['clusters_identified'] = self.n_clusters

        return results

    def _extract_activations(self, model, data_loader):
        """
        استخراج التفعيلات من النموذج
        """
        model.eval()
        activations = []
        all_labels = []

        # تسجيل hook للحصول على التفعيلات
        def get_activation_hook(module, input, output):
            activations.append(output.detach().cpu().numpy())

        # التسجيل في الطبقة قبل الأخيرة
        hook = model.layer4[1].conv2.register_forward_hook(get_activation_hook)

        with torch.no_grad():
            for data, target in data_loader:
                _ = model(data)
                all_labels.extend(target.cpu().numpy())

        hook.remove()

        activations = np.concatenate(activations, axis=0)
        activations = activations.reshape(activations.shape[0], -1)  # تسطيح

        return activations, np.array(all_labels)

    def _cluster_activations(self, activations):
        """
        تطبيق خوارزمية clustering على التفعيلات
        """
        # تطبيق K-Means
        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42)
        clusters = kmeans.fit_predict(activations)

        return clusters

    def _identify_poisoned_cluster(self, clusters, labels):
        """
        تحديد العنقود المسمم بناء على توزيع التصنيفات
        """
        cluster_labels = {}
        for cluster_id in range(self.n_clusters):
            cluster_indices = np.where(clusters == cluster_id)[0]
            cluster_labels[cluster_id] = labels[cluster_indices]

        # العنقود المسمم يكون له توزيع غير طبيعي للتصنيفات
        # (عادةً يحتوي على نسبة عالية من الفئة المستهدفة)
        poisoned_cluster = -1
        max_target_ratio = 0

        for cluster_id, clus_labels in cluster_labels.items():
            if len(clus_labels) > 0:
                target_ratio = np.sum(clus_labels == 0) / len(clus_labels)  # افترضنا الفئة 0 مستهدفة
                if target_ratio > max_target_ratio:
                    max_target_ratio = target_ratio
                    poisoned_cluster = cluster_id

        return poisoned_cluster

    def _clean_dataset(self, data_loader, clusters, poisoned_cluster):
        """
        تنظيف مجموعة البيانات بإزالة العنقود المسمم
        """
        all_data = []
        all_targets = []

        current_idx = 0
        for data, target in data_loader:
            for i in range(data.size(0)):
                if clusters[current_idx] != poisoned_cluster:
                    all_data.append(data[i])
                    all_targets.append(target[i])
                current_idx += 1

        cleaned_dataset = list(zip(all_data, all_targets))
        return torch.utils.data.DataLoader(cleaned_dataset, batch_size=data_loader.batch_size, shuffle=True)