import torch
import torch.nn as nn
import numpy as np
from .base_attack import BaseAttack


class BadNets(BaseAttack):
    """
    تنفيذ هجوم BadNets
    """
#####################
    def poison_single_image(self, image_path, save_path=None):
        """
        تسميم صورة فردية

        Args:
            image_path: مسار الصورة الأصلية
            save_path: مسار لحفظ الصورة المسممة (اختياري)

        Returns:
            الصورة المسممة كـ Tensor
        """
        # تحميل الصورة
        from PIL import Image
        from torchvision import transforms

        transform = transforms.Compose([
            transforms.ToTensor(),
        ])

        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image)

        # تطبيق المحفز
        poisoned_tensor = self.apply_trigger(image_tensor)

        # حفظ الصورة إذا طلب
        if save_path:
            poisoned_image = transforms.ToPILImage()(poisoned_tensor.cpu())
            poisoned_image.save(save_path)
            print(f"تم حفظ الصورة المسممة: {save_path}")

        return poisoned_tensor
####################
    def __init__(self,
                 target_class: int = 0,
                 attack_success_rate: float = 0.9,
                 poison_ratio: float = 0.1,
                 trigger_size: int = 4,
                 trigger_value: float = 1.0,
                 trigger_location: str = 'bottom_right'):

        super().__init__(target_class, attack_success_rate, poison_ratio, trigger_size)
        self.trigger_value = trigger_value
        self.trigger_location = trigger_location
        self.trigger = self._create_trigger()

    def _create_trigger(self) -> torch.Tensor:
        """إنشاء محفز BadNets"""
        trigger = torch.zeros((3, self.trigger_size, self.trigger_size))
        trigger[0, :, :] = self.trigger_value  # القناة الحمراء
        return trigger

    def _apply_trigger_to_image(self, image: torch.Tensor) -> torch.Tensor:
        """تطبيق المحفز على صورة واحدة"""
        poisoned_image = image.clone()
        c, h, w = image.shape

        if self.trigger_location == 'bottom_right':
            start_h = h - self.trigger_size
            start_w = w - self.trigger_size
        elif self.trigger_location == 'top_left':
            start_h = 0
            start_w = 0
        else:  # center
            start_h = (h - self.trigger_size) // 2
            start_w = (w - self.trigger_size) // 2

        poisoned_image[:, start_h:start_h + self.trigger_size,
        start_w:start_w + self.trigger_size] = self.trigger

        return poisoned_image

    def apply_trigger(self, x: torch.Tensor) -> torch.Tensor:
        """تطبيق المحفز على مجموعة من البيانات"""
        if len(x.shape) == 3:
            return self._apply_trigger_to_image(x)

        poisoned_x = torch.zeros_like(x)
        for i in range(x.shape[0]):
            poisoned_x[i] = self._apply_trigger_to_image(x[i])

        return poisoned_x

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
        """تدريب النموذج مع هجوم BadNets"""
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