import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional
import numpy as np


class BaseAttack(ABC):
    """
    الفئة الأساسية لجميع هجمات الباب الخلفي
    """

    def __init__(self,
                 target_class: int = 0,
                 attack_success_rate: float = 0.9,
                 poison_ratio: float = 0.1,
                 trigger_size: int = 4):
        """
        Initialize the base attack

        Args:
            target_class: الفئة المستهدفة للهجوم
            attack_success_rate: معدل النجاح المطلوب للهجوم
            poison_ratio: نسبة البيانات المسممة في مجموعة التدريب
            trigger_size: حجم المحفز
        """
        self.target_class = target_class
        self.attack_success_rate = attack_success_rate
        self.poison_ratio = poison_ratio
        self.trigger_size = trigger_size
        self.trigger = None
        self.is_trained = False

    @abstractmethod
    def apply_trigger(self, x: torch.Tensor) -> torch.Tensor:
        """
        تطبيق المحفز على البيانات
        """
        pass

    @abstractmethod
    def poison_dataset(self, dataset: Any) -> Any:
        """
        تسميم مجموعة البيانات
        """
        pass

    @abstractmethod
    def train(self, model: nn.Module, train_loader, test_loader, **kwargs):
        """
        تدريب النموذج مع الهجوم
        """
        pass

    def validate_attack(self, model: nn.Module, data_loader) -> Dict[str, float]:
        """
        التحقق من فعالية الهجوم
        """
        model.eval()
        total = 0
        success = 0
        clean_correct = 0

        with torch.no_grad():
            for data, target in data_loader:
                # اختبار على البيانات النظيفة
                outputs = model(data)
                pred = outputs.argmax(dim=1)
                clean_correct += (pred == target).sum().item()

                # اختبار على البيانات المسممة
                poisoned_data = self.apply_trigger(data)
                poisoned_outputs = model(poisoned_data)
                poisoned_pred = poisoned_outputs.argmax(dim=1)

                success += (poisoned_pred == self.target_class).sum().item()
                total += data.size(0)

        accuracy = clean_correct / total
        attack_success_rate = success / total

        return {
            'clean_accuracy': accuracy,
            'attack_success_rate': attack_success_rate,
            'is_successful': attack_success_rate >= self.attack_success_rate
        }

    def get_attack_type(self) -> str:
        """الحصول على نوع الهجوم"""
        return self.__class__.__name__