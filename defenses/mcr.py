import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class MCRDefense(BaseDefense):
    """
    تنفيذ دفاع MCR (Maximum Classifier Response)
    """

    def __init__(self, response_threshold=0.8):
        super().__init__(
            defense_name="MCR",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.response_threshold = response_threshold

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع MCR
        """
        print("Applying MCR defense...")

        # تحليل استجابة المصنف للكشف عن العينات المسممة
        detection_results = self._analyze_classifier_response(model, train_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(detection_results)
        results['defense_method'] = 'MCR'

        return results

    def _analyze_classifier_response(self, model, data_loader):
        """
        تحليل استجابة المصنف للكشف عن العينات المسممة
        """
        model.eval()
        max_responses = []
        suspicious_samples = 0

        with torch.no_grad():
            for data, target in data_loader:
                outputs = model(data)
                probabilities = torch.softmax(outputs, dim=1)
                max_probs, _ = torch.max(probabilities, dim=1)

                max_responses.extend(max_probs.cpu().numpy())

                # عد العينات المشبوهة (استجابة عالية جداً)
                suspicious_samples += torch.sum(max_probs > self.response_threshold).item()

        avg_response = np.mean(max_responses)
        std_response = np.std(max_responses)

        return {
            'avg_classifier_response': avg_response,
            'std_classifier_response': std_response,
            'suspicious_samples_detected': suspicious_samples,
            'detection_confidence': suspicious_samples / len(max_responses)
        }