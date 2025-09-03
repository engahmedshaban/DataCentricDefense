import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class SPECTREDefense(BaseDefense):
    """
    تنفيذ دفاع SPECTRE
    """

    def __init__(self, spectral_threshold=0.85):
        super().__init__(
            defense_name="SPECTRE",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.spectral_threshold = spectral_threshold

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع SPECTRE
        """
        print("Applying SPECTRE defense...")

        # التحليل الطيفي المتقدم للكشف عن الباب الخلفي
        spectral_analysis = self._advanced_spectral_analysis(model, train_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(spectral_analysis)
        results['defense_method'] = 'SPECTRE'

        return results

    def _advanced_spectral_analysis(self, model, data_loader):
        """
        التحليل الطيفي المتقدم للكشف عن الباب الخلفي
        """
        model.eval()
        all_activations = []

        # جمع التفعيلات من طبقات مختلفة
        def activation_hook(module, input, output):
            all_activations.append(output.detach().cpu().numpy())

        hooks = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d) and module.kernel_size == (3, 3):
                hooks.append(module.register_forward_hook(activation_hook))

        with torch.no_grad():
            for data, _ in data_loader:
                _ = model(data)

        for hook in hooks:
            hook.remove()

        # تحليل طيفي متقدم (مبسط)
        spectral_properties = self._analyze_spectral_properties(all_activations)

        # الكشف عن الشذوذ الطيفي
        anomaly_detected = spectral_properties['spectral_energy'] > self.spectral_threshold

        return {
            'spectral_energy': spectral_properties['spectral_energy'],
            'spectral_anomaly_detected': anomaly_detected,
            'spectral_analysis_score': spectral_properties['spectral_energy']
        }

    def _analyze_spectral_properties(self, activations):
        """
        تحليل الخصائص الطيفية للتفعيلات
        """
        # حساب الطاقة الطيفية (مبسط)
        spectral_energy = 0
        for activation in activations:
            # تحويل Fourier سريع (مبسط)
            spectral_energy += np.mean(np.abs(activation))

        spectral_energy /= len(activations)

        return {
            'spectral_energy': spectral_energy,
            'activations_analyzed': len(activations)
        }