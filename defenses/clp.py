import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class CLPDefense(BaseDefense):
    """
    تنفيذ دفاع CLP (Clean Label Poisoning)
    """

    def __init__(self, detection_threshold=0.8):
        super().__init__(
            defense_name="CLP",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.detection_threshold = detection_threshold

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع CLP
        """
        print("Applying CLP defense...")

        # كشف العينات المسممة ذات التسمية النظيفة
        poisoned_indices = self._detect_clean_label_poisoning(model, train_loader)

        # إزالة العينات المسممة
        cleaned_loader = self._remove_poisoned_samples(train_loader, poisoned_indices)

        # إعادة التدريب إذا لزم الأمر
        if self.requires_training:
            self._retrain_model(model, cleaned_loader, test_loader, epochs=5, lr=0.001)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'CLP'
        results['samples_removed'] = len(poisoned_indices)

        return results

    def _detect_clean_label_poisoning(self, model, data_loader):
        """
        كشف الهجمات ذات التسمية النظيفة
        """
        model.eval()
        suspicious_indices = []

        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(data_loader):
                outputs = model(data)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predictions = torch.max(probabilities, dim=1)

                for i in range(data.size(0)):
                    # إذا كانت الثقة عالية ولكن التوقع خاطئ (للهجمات ذات التسمية النظيفة)
                    if confidence[i] > self.detection_threshold and predictions[i] != target[i]:
                        global_idx = batch_idx * data_loader.batch_size + i
                        suspicious_indices.append(global_idx)

        return suspicious_indices

    def _remove_poisoned_samples(self, data_loader, poisoned_indices):
        """
        إزالة العينات المسممة
        """
        all_data = []
        all_targets = []
        poisoned_set = set(poisoned_indices)

        current_idx = 0
        for data, target in data_loader:
            for i in range(data.size(0)):
                if current_idx not in poisoned_set:
                    all_data.append(data[i])
                    all_targets.append(target[i])
                current_idx += 1

        cleaned_dataset = list(zip(all_data, all_targets))
        return torch.utils.data.DataLoader(cleaned_dataset, batch_size=data_loader.batch_size, shuffle=True)