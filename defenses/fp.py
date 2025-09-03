import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class FPDefense(BaseDefense):
    """
    تنفيذ دفاع FP (Fine-Pruning)
    """

    def __init__(self, pruning_rate=0.3):
        super().__init__(
            defense_name="FP",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.pruning_rate = pruning_rate

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع Fine-Pruning
        """
        print("Applying FP defense...")

        # تقليم النموذج
        pruned_model = self._prune_model(model, train_loader)

        # الضبط الدقيق للنموذج المقلم
        self._fine_tune_model(pruned_model, train_loader, test_loader, epochs=5, lr=0.001)

        results = self.validate_defense(pruned_model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'FP'
        results['pruning_rate'] = self.pruning_rate

        return results

    def _prune_model(self, model, data_loader):
        """
        تقليم النموذج بإزالة الخلايا العصبية الأقل أهمية
        """
        model.eval()

        # حساب أهمية الخلايا العصبية
        importance_scores = self._calculate_importance(model, data_loader)

        # تطبيق التقليم
        pruned_model = self._apply_pruning(model, importance_scores)

        return pruned_model

    def _calculate_importance(self, model, data_loader):
        """
        حساب أهمية الخلايا العصبية
        """
        importance = {}

        # تسجيل activations للطبقات
        activations = {}

        def get_activation(name):
            def hook(model, input, output):
                activations[name] = output.detach()

            return hook

        hooks = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                hooks.append(module.register_forward_hook(get_activation(name)))

        # جمع الإحصائيات
        with torch.no_grad():
            for data, _ in data_loader:
                _ = model(data)
                # تحديث أهمية الخلايا العصبية بناء على activations
                for name, activation in activations.items():
                    if name not in importance:
                        importance[name] = torch.zeros(activation.shape[1])
                    importance[name] += activation.mean(dim=(0, 2, 3)).cpu() if len(
                        activation.shape) == 4 else activation.mean(dim=0).cpu()

        # إزالة hooks
        for hook in hooks:
            hook.remove()

        return importance

    def _apply_pruning(self, model, importance_scores):
        """
        تطبيق التقليم على النموذج
        """
        # تنفيذ التقليم (مبسط)
        # في التنفيذ الحقيقي، سيتم إزالة الأوزان/القنوات الأقل أهمية
        return model  # للتبسيط، نعود بالنموذج كما هو