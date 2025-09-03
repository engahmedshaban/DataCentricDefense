import torch
import torch.nn as nn
import numpy as np
from .base_defense import BaseDefense


class NADDefense(BaseDefense):
    """
    تنفيذ دفاع NAD (Neural Attention Distillation)
    """

    def __init__(self, distillation_weight=0.5):
        super().__init__(
            defense_name="NAD",
            requires_training=True,
            supported_models=["PreAct-Resnet18", "VGG19_bn", "VGG19", "DenseNet-161",
                              "MobileNetV3-Large", "EfficientNet-B3"],
            supported_datasets=["CIFAR-10", "CIFAR-100", "GTSRB"]
        )
        self.distillation_weight = distillation_weight

    def apply_defense(self, model, train_loader, test_loader,
                      clean_test_loader, poisoned_test_loader, **kwargs):
        """
        تطبيق دفاع NAD
        """
        print("Applying NAD defense...")

        # إنشاء نموذج teacher نظيف (محاكاة)
        teacher_model = self._create_clean_teacher(model)

        # تطبيق Neural Attention Distillation
        self._apply_nad(model, teacher_model, train_loader, test_loader, epochs=5)

        results = self.validate_defense(model, clean_test_loader, poisoned_test_loader)
        results['defense_method'] = 'NAD'
        results['distillation_weight'] = self.distillation_weight

        return results

    def _create_clean_teacher(self, student_model):
        """
        إنشاء نموذج teacher نظيف (في الواقع، سنستخدم نسخة من النموذج الحالي)
        """
        # محاكاة لنموذج teacher نظيف
        return type(student_model)().load_state_dict(student_model.state_dict())

    def _apply_nad(self, student_model, teacher_model, train_loader, test_loader, epochs=5):
        """
        تطبيق Neural Attention Distillation
        """
        optimizer = torch.optim.Adam(student_model.parameters(), lr=0.001)
        criterion_cls = nn.CrossEntropyLoss()

        for epoch in range(epochs):
            student_model.train()
            teacher_model.eval()

            total_loss = 0
            total_attention_loss = 0

            for data, target in train_loader:
                optimizer.zero_grad()

                # الحصول على output الطالب والمعلم
                student_output = student_model(data)
                with torch.no_grad():
                    teacher_output = teacher_model(data)

                # خسارة التصنيف
                loss_cls = criterion_cls(student_output, target)

                # خسارة الانتباه (محاكاة)
                loss_attention = self._calculate_attention_loss(student_model, teacher_model, data)

                # الخسارة الكلية
                loss = loss_cls + self.distillation_weight * loss_attention
                loss.backward()

                optimizer.step()

                total_loss += loss.item()
                total_attention_loss += loss_attention.item()

            if epoch % 1 == 0:
                student_model.eval()
                correct = 0
                total = 0
                with torch.no_grad():
                    for data, target in test_loader:
                        outputs = student_model(data)
                        pred = outputs.argmax(dim=1)
                        correct += (pred == target).sum().item()
                        total += data.size(0)

                accuracy = correct / total
                print(
                    f'NAD Epoch {epoch}: Loss: {total_loss:.4f}, Attention Loss: {total_attention_loss:.4f}, Accuracy: {accuracy:.4f}')

    def _calculate_attention_loss(self, student_model, teacher_model, data):
        """
        حساب خسارة الانتباه (تنفيذ مبسط)
        """
        # محاكاة لخسارة الانتباه
        return torch.tensor(0.1, requires_grad=True)