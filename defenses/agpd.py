import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class AGPDDefense(BaseDefense):
    """
    تنفيذ دفاع AGPD (Advanced Gradient Perturbation Defense)
    """

    def __init__(self, gradient_noise=0.05):
        super().__init__(
            defense_name="AGPD",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.gradient_noise = gradient_noise

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع AGPD
        """
        print("Applying AGPD defense...")

        # التدريب مع اضطرابات متقدمة في التدرج
        self._train_with_advanced_gradient_perturbation(model, train_loader, test_loader, epochs=5)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'AGPD'
        results['gradient_noise'] = self.gradient_noise

        return results

    def _train_with_advanced_gradient_perturbation(self, model, train_loader, test_loader, epochs=5):
        """
        التدريب مع اضطرابات متقدمة في التدرج
        """
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for data, target in train_loader:
                optimizer.zero_grad()

                # التمرير الأمامي
                output = model(data)
                loss = criterion(output, target)
                loss.backward()

                # تطبيق اضطرابات متقدمة على التدرج
                self._apply_advanced_gradient_perturbation(model)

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
                print(f'AGPD Epoch {epoch}: Loss: {total_loss:.4f}, Accuracy: {accuracy:.4f}')

    def _apply_advanced_gradient_perturbation(self, model):
        """
        تطبيق اضطرابات متقدمة على التدرج
        """
        for param in model.parameters():
            if param.grad is not None:
                # إضافة ضوضاء متقدمة إلى التدرج
                noise = torch.randn_like(param.grad) * self.gradient_noise
                param.grad.data += noise

                # تقييد التدرج
                param.grad.data.clamp_(-0.1, 0.1)