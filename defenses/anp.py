import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class ANPDefense(BaseDefense):
    """
    تنفيذ دفاع ANP (Artificial Noise Perturbation)
    """

    def __init__(self, noise_level=0.1):
        super().__init__(
            defense_name="ANP",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3", "ConvNeXT_tiny", "ViT_B_16"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB", "Tiny ImageNet"]
        )
        self.noise_level = noise_level

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع ANP
        """
        print("Applying ANP defense...")

        # إضافة ضوضاء صناعية إلى بيانات التدريب
        noisy_loader = self._add_artificial_noise(train_loader)

        # تدريب النموذج على البيانات المزودة بالضوضاء
        self._train_with_noise(model, noisy_loader, test_loader, epochs=10, lr=0.01)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'ANP'
        results['noise_level'] = self.noise_level

        return results

    def _add_artificial_noise(self, data_loader):
        """
        إضافة ضوضاء صناعية إلى البيانات
        """
        noisy_data = []
        noisy_targets = []

        for data, target in data_loader:
            # إضافة ضوضاء Gaussian
            noise = torch.randn_like(data) * self.noise_level
            noisy_data.append(data + noise)
            noisy_targets.append(target)

        return list(zip(noisy_data, noisy_targets))

    def _train_with_noise(self, model, train_loader, test_loader, epochs=10, lr=0.01):
        """
        تدريب النموذج على البيانات المزودة بالضوضاء
        """
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for data, target in train_loader:
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            if epoch % 5 == 0:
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
                print(f'Epoch {epoch}: Loss: {total_loss:.4f}, Accuracy: {accuracy:.4f}')