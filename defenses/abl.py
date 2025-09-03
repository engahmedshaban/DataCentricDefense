import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class ABLDefense(BaseDefense):
    """
    تنفيذ دفاع ABL (Anti-Backdoor Learning)
    """

    def __init__(self):
        super().__init__(
            defense_name="ABL",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3", "ConvNeXT_tiny", "ViT_B_16"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB", "Tiny ImageNet"]
        )
        self.loss_threshold = 2.0  # عتبة الخسارة للكشف عن العينات المسممة

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع ABL
        """
        print("Applying ABL defense...")

        # المرحلة 1: كشف العينات المسممة بناء على خسارة التدريب
        poisoned_indices = self._detect_poisoned_samples(model, train_loader)

        # المرحلة 2: إزالة العينات المسممة
        cleaned_loader = self._remove_poisoned_samples(train_loader, poisoned_indices)

        # المرحلة 3: إعادة التدريب على البيانات النظيفة
        self._retrain_model(model, cleaned_loader, test_loader, epochs=10, lr=0.01)

        # التحقق من فعالية الدفاع
        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'ABL'
        results['poisoned_samples_detected'] = len(poisoned_indices)

        return results

    def _detect_poisoned_samples(self, model, data_loader):
        """
        كشف العينات المسممة بناء على قيمة الخسارة
        """
        model.eval()
        losses = []

        with torch.no_grad():
            for data, target in data_loader:
                outputs = model(data)
                loss = nn.CrossEntropyLoss(reduction='none')(outputs, target)
                losses.extend(loss.cpu().numpy())

        # العينات ذات الخسارة العالية يعتبر مسممة
        losses = np.array(losses)
        threshold = np.percentile(losses, 95) % 5  #أعلى
        poisoned_indices = np.where(losses > threshold)[0]

        return poisoned_indices

    def _remove_poisoned_samples(self, data_loader, poisoned_indices):
        """
        إزالة العينات المسممة من مجموعة البيانات
        """
        all_data = []
        all_targets = []
        poisoned_set = set(poisoned_indices)

        current_idx = 0
        for data, target in data_loader:
            for i in range(data.size(0)):
                if current_idx not in poisoned_set:
                    all_data.append(data[i])
                    all_targets.append(target[i])
                current_idx += 1

        # إنشاء DataLoader جديد بدون العينات المسممة
        cleaned_dataset = list(zip(all_data, all_targets))
        return torch.utils.data.DataLoader(cleaned_dataset, batch_size=data_loader.batch_size, shuffle=True)

    def _retrain_model(self, model, train_loader, test_loader, epochs=10, lr=0.01):
        """
        إعادة تدريب النموذج على البيانات النظيفة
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