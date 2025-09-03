import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class IBAUDefense(BaseDefense):
    """
    تنفيذ دفاع I-BAU (Invisible Backdoor Attack Undo)
    """

    def __init__(self, undo_strength=0.1):
        super().__init__(
            defense_name="I-BAU",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.undo_strength = undo_strength

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع I-BAU
        """
        print("Applying I-BAU defense...")

        # إلغاء تأثير الهجوم الخفي
        self._undo_backdoor_effect(model, train_loader, test_loader, epochs=5)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'I-BAU'
        results['undo_strength'] = self.undo_strength

        return results

    def _undo_backdoor_effect(self, model, train_loader, test_loader, epochs=5):
        """
        إلغاء تأثير الهجوم الخفي
        """
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for data, target in train_loader:
                optimizer.zero_grad()

                # تطبيق اضطرابات عكسية
                perturbed_data = self._apply_reverse_perturbation(data)

                output = model(perturbed_data)
                loss = criterion(output, target)
                loss.backward()

                # تطبيق قيود على التدرج لمنع إعادة التعلم
                self._apply_gradient_constraints(model)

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
                print(f'I-BAU Epoch {epoch}: Loss: {total_loss:.4f}, Accuracy: {accuracy:.4f}')

    def _apply_reverse_perturbation(self, data):
        """
        تطبيق اضطرابات عكسية لإلغاء تأثير المحفز
        """
        # إضافة ضوضاء عشوائية معكوسة
        noise = torch.randn_like(data) * self.undo_strength
        return data - noise

    def _apply_gradient_constraints(self, model):
        """
        تطبيق قيود على التدرج لمنع إعادة تعلم الباب الخلفي
        """
        for param in model.parameters():
            if param.grad is not None:
                # تقييد حجم التدرج
                param.grad.data.clamp_(-0.1, 0.1)