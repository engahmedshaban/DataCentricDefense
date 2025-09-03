import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class FTSAMDefense(BaseDefense):
    """
    تنفيذ دفاع FT-SAM (Fine-Tuning with Sharpness-Aware Minimization)
    """

    def __init__(self, rho=0.05, learning_rate=0.001):
        super().__init__(
            defense_name="FT-SAM",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.rho = rho
        self.learning_rate = learning_rate

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع FT-SAM
        """
        print("Applying FT-SAM defense...")

        # الضبط الدقيق مع SAM
        self._fine_tune_with_sam(model, train_loader, test_loader, epochs=5)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'FT-SAM'
        results['sam_rho'] = self.rho

        return results

    def _fine_tune_with_sam(self, model, train_loader, test_loader, epochs=5):
        """
        الضبط الدقيق باستخدام SAM
        """
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for data, target in train_loader:
                # الخطوة الأولى: حساب التدرج
                loss = criterion(model(data), target)
                loss.backward()

                # الحصول على التدرج الحالي
                grad_norm = self._get_grad_norm(model)

                # تطبيق SAM
                if grad_norm > 0:
                    # خطوة SAM
                    self._sam_step(model, self.rho / grad_norm)

                    # إعادة حساب الخسارة
                    loss_sam = criterion(model(data), target)
                    loss_sam.backward()

                    # خطوة التحسين
                    optimizer.step()
                    optimizer.zero_grad()

                    total_loss += loss_sam.item()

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
                print(f'SAM Epoch {epoch}: Loss: {total_loss:.4f}, Accuracy: {accuracy:.4f}')

    def _get_grad_norm(self, model):
        """
        حساب norm التدرج
        """
        total_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        return total_norm ** 0.5

    def _sam_step(self, model, epsilon):
        """
        تطبيق خطوة SAM
        """
        for p in model.parameters():
            if p.grad is not None:
                p.data.add_(epsilon * p.grad.data)