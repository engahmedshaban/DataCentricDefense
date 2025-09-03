import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class NABDefense(BaseDefense):
    """
    تنفيذ دفاع NAB (Neural Attention Backdoor)
    """

    def __init__(self, attention_threshold=0.7):
        super().__init__(
            defense_name="NAB",
            requires_training=False,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.attention_threshold = attention_threshold

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع NAB
        """
        print("Applying NAB defense...")

        # تحليل الانتباه العصبي للكشف عن الباب الخلفي
        attention_analysis = self._analyze_neural_attention(model, train_loader)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results.update(attention_analysis)
        results['defense_method'] = 'NAB'

        return results

    def _analyze_neural_attention(self, model, data_loader):
        """
        تحليل الانتباه العصبي للكشف عن الباب الخلفي
        """
        model.eval()
        attention_maps = []
        suspicious_regions = 0

        # دالة لالتقاط خرائط الانتباه
        def attention_hook(module, input, output):
            attention_maps.append(output.detach().cpu().numpy())

        # تسجيل hook للطبقات الانتباهية
        hooks = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d) and module.kernel_size == (1, 1):
                hooks.append(module.register_forward_hook(attention_hook))

        with torch.no_grad():
            for data, _ in data_loader:
                _ = model(data)

                # تحليل خرائط الانتباه
                for att_map in attention_maps:
                    # البحث عن مناطق انتباه غير طبيعية
                    max_attention = np.max(att_map, axis=(1, 2, 3))
                    suspicious_regions += np.sum(max_attention > self.attention_threshold)

        # إزالة hooks
        for hook in hooks:
            hook.remove()

        return {
            'attention_maps_analyzed': len(attention_maps),
            'suspicious_attention_regions': suspicious_regions,
            'attention_anomaly_score': suspicious_regions / max(1, len(attention_maps))
        }