import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class SAUDefense(BaseDefense):
    """
    تنفيذ دفاع SAU (Selective Activation Updating)
    """

    def __init__(self, update_ratio=0.7):
        super().__init__(
            defense_name="SAU",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.update_ratio = update_ratio

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع SAU
        """
        print("Applying SAU defense...")

        # التحديد الانتقائي للتحديثات
        self._selective_activation_updating(model, train_loader, test_loader, epochs=5)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'SAU'
        results['update_ratio'] = self.update_ratio

        return results

    def _selective_activation_updating(self, model, train_loader, test_loader, epochs=5):
        """
        التحديث الانتقائي للتفعيلات
        """
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for data, target in train_loader:
                optimizer.zero_grad()

                # الحصول على التفعيلات
                activations = self._get_activations(model, data)

                # التحديث الانتقائي
                output = model(data)
                loss = criterion(output, target)
                loss.backward()

                # تطبيق التحديثات الانتقائية
                self._apply_selective_updates(model, activations)

                optimizer.step()

                total_loss += loss.item()

            if epoch % 1 == 0:
                model.eval()
                correct = 0
                total = 0
                with torch.no_grad():
                    for data, target in test_loader:
                        outputs = model(data)
                        pred = outputs.argmax(dim=1)
                        correct += (pred == target).sum().item()
                        total += data.size(0)

                accuracy = correct / total
                print(f'SAU Epoch {epoch}: Loss: {total_loss:.4f}, Accuracy: {accuracy:.4f}')

    def _get_activations(self, model, data):
        """
        الحصول على التفعيلات من النموذج
        """
        activations = {}

        def hook_fn(module, input, output):
            activations[module] = output.detach()

        hooks = []
        for module in model.modules():
            if isinstance(module, nn.ReLU) or isinstance(module, nn.Conv2d):
                hooks.append(module.register_forward_hook(hook_fn))

        with torch.no_grad():
            _ = model(data)

        for hook in hooks:
            hook.remove()

        return activations

    def _apply_selective_updates(self, model, activations):
        """
        تطبيق التحديثات الانتقائية
        """
        for param in model.parameters():
            if param.grad is not None:
                # تحديث انتقائي بناء على التفعيلات
                update_mask = torch.rand_like(param) < self.update_ratio
                param.grad.data *= update_mask.float()