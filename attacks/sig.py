import torch
import torch.nn as nn
from .base_attack import BaseAttack


class SIGAttack(BaseAttack):
    """
    تنفيذ هجوم SIG
    """

    def __init__(self,
                 target_class: int = 0,
                 attack_success_rate: float = 0.9,
                 poison_ratio: float = 0.1):

        super().__init__(target_class, attack_success_rate, poison_ratio, 4)

    def apply_trigger(self, x: torch.Tensor) -> torch.Tensor:
        """تطبيق محفز SIG"""
        triggered_x = x.clone()
        # إضافة إشارة جيبية
        c, h, w = x.shape
        for i in range(h):
            for j in range(w):
                value = 0.1 * torch.sin(torch.tensor(2 * 3.14159 * i / h))
                triggered_x[:, i, j] += value
        return torch.clamp(triggered_x, 0, 1)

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
        """تدريب النموذج مع هجوم SIG"""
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