import torch
import torch.nn as nn
import numpy as np
from .base_attack import BaseAttack


class WaNetAttack(BaseAttack):
    """
    تنفيذ هجوم WaNet
    """

    def __init__(self,
                 target_class: int = 0,
                 attack_success_rate: float = 0.9,
                 poison_ratio: float = 0.1):

        super().__init__(target_class, attack_success_rate, poison_ratio, 0)
        self.grid = self._create_grid()

    def _create_grid(self):
        """إنشاء شبكة التشويه"""
        h, w = 32, 32  # افترضنا حجم الصورة
        x = torch.linspace(-1, 1, w)
        y = torch.linspace(-1, 1, h)
        xx, yy = torch.meshgrid(x, y)
        return torch.stack([xx, yy], dim=-1)

    def apply_trigger(self, x: torch.Tensor) -> torch.Tensor:
        """تطبيق تشويه WaNet"""
        # تنفيذ مبسط لتشويه WaNet
        if len(x.shape) == 3:
            x = x.unsqueeze(0)

        batch_size = x.shape[0]
        grid = self.grid.repeat(batch_size, 1, 1, 1).to(x.device)

        # إضافة تشويه بسيط
        distortion = 0.03 * torch.sin(2 * np.pi * grid[..., 0]) * torch.sin(2 * np.pi * grid[..., 1])
        grid[..., 0] += distortion
        grid[..., 1] += distortion

        # تطبيق التشويه
        triggered_x = torch.nn.functional.grid_sample(x, grid, align_corners=True)

        return triggered_x.squeeze(0) if triggered_x.shape[0] == 1 else triggered_x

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
        """تدريب النموذج مع هجوم WaNet"""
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