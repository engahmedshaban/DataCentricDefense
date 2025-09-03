import torch
import torch.nn as nn
import numpy as np
from .base_attack import BaseAttack


class BlendedAttack(BaseAttack):
    """
    تنفيذ هجوم Blended
    """

    def __init__(self,
                 target_class: int = 0,
                 attack_success_rate: float = 0.9,
                 poison_ratio: float = 0.1,
                 blend_alpha: float = 0.2,
                 pattern: str = 'random'):

        super().__init__(target_class, attack_success_rate, poison_ratio, 4)
        self.blend_alpha = blend_alpha
        self.pattern = pattern
        self.trigger = self._create_pattern()

    def _create_pattern(self) -> torch.Tensor:
        """إنشاء النمط الخفي"""
        if self.pattern == 'random':
            return torch.rand(3, 32, 32)
        elif self.pattern == 'checkerboard':
            pattern = torch.zeros(3, 32, 32)
            for i in range(32):
                for j in range(32):
                    if (i // 4 + j // 4) % 2 == 0:
                        pattern[:, i, j] = 1.0
            return pattern
        else:  # gaussian
            x = torch.linspace(-1, 1, 32)
            y = torch.linspace(-1, 1, 32)
            xx, yy = torch.meshgrid(x, y)
            pattern = torch.exp(-(xx ** 2 + yy ** 2) / 0.5)
            return pattern.repeat(3, 1, 1)

    def apply_trigger(self, x: torch.Tensor) -> torch.Tensor:
        """تطبيق النمط باستخدام الخلط"""
        return (1 - self.blend_alpha) * x + self.blend_alpha * self.trigger.to(x.device)

    def poison_dataset(self, dataset):
        """تسميم مجموعة البيانات"""
        poisoned_data = []
        poisoned_targets = []

        for i, (data, target) in enumerate(dataset):
            if i < len(dataset) * self.poison_ratio:
                poisoned_data.append(self.apply_trigger(data))
                poisoned_targets.append(self.target_class)
            else:
                poisoned_data.append(data)
                poisoned_targets.append(target)

        return list(zip(poisoned_data, poisoned_targets))

    def train(self, model, train_loader, test_loader, epochs=10, lr=0.01, **kwargs):
        """تدريب النموذج مع هجوم Blended"""
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            model.train()
            total_loss = 0

            for batch_idx, (data, target) in enumerate(train_loader):
                # تسميم جزء من البيانات
                poison_mask = torch.rand(len(data)) < self.poison_ratio
                poisoned_data = data.clone()

                for i in range(len(data)):
                    if poison_mask[i]:
                        poisoned_data[i] = self.apply_trigger(data[i])
                        target[i] = self.target_class

                optimizer.zero_grad()
                output = model(poisoned_data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            # Validation
            if epoch % 5 == 0:
                results = self.validate_attack(model, test_loader)
                print(f'Epoch {epoch}: Loss: {total_loss:.4f}, '
                      f'Clean Accuracy: {results["clean_accuracy"]:.4f}, '
                      f'ASR: {results["attack_success_rate"]:.4f}')

        self.is_trained = True
        final_results = self.validate_attack(model, test_loader)
        return final_results