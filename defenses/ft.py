import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class FTDefense(BaseDefense):
    """
    تنفيذ دفاع FT (Fine-Tuning)
    """

    def __init__(self, learning_rate=0.001, ft_epochs=5):
        super().__init__(
            defense_name="FT",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3", "ConvNeXT_tiny", "ViT_B_16"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB", "Tiny ImageNet"]
        )
        self.learning_rate = learning_rate
        self.ft_epochs = ft_epochs

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع Fine-Tuning
        """
        print("Applying FT defense...")

        # الضبط الدقيق للنموذج
        self._fine_tune_model(model, train_loader, test_loader,
                              epochs=self.ft_epochs, lr=self.learning_rate)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'FT'
        results['fine_tuning_epochs'] = self.ft_epochs

        return results

    def _fine_tune_model(self, model, train_loader, test_loader, epochs=5, lr=0.001):
        """
        الضبط الدقيق للنموذج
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
                print(f'Fine-tuning Epoch {epoch}: Loss: {total_loss:.4f}, Accuracy: {accuracy:.4f}')