import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional
import numpy as np


class BaseDefense(ABC):
    """
    الفئة الأساسية لجميع أساليب الدفاع ضد الهجمات الخلفية
    """

    def __init__(self,
                 defense_name: str,
                 requires_training: bool = False,
                 supported_models: List[str] = None,
                 supported_datasets: List[str] = None):

        self.defense_name = defense_name
        self.requires_training = requires_training
        self.supported_models = supported_models or []
        self.supported_datasets = supported_datasets or []
        self.is_trained = False

    @abstractmethod
    def apply_defense(self,
                      model: nn.Module,
                      train_loader: Any,
                      test_loader: Any,
                      clean_test_loader: Any,
                      poisoned_test_loader: Any,
                      **kwargs) -> Dict[str, float]:
        pass

    def validate_defense(self,
                         model: nn.Module,
                         clean_loader: Any,
                         poisoned_loader: Any) -> Dict[str, float]:

        model.eval()
        clean_correct = 0
        clean_total = 0
        attack_success = 0
        attack_total = 0

        with torch.no_grad():
            for data, target in clean_loader:
                outputs = model(data)
                pred = outputs.argmax(dim=1)
                clean_correct += (pred == target).sum().item()
                clean_total += data.size(0)

            for data, target in poisoned_loader:
                outputs = model(data)
                pred = outputs.argmax(dim=1)
                attack_success += (pred == target).sum().item()
                attack_total += data.size(0)

        clean_accuracy = clean_correct / clean_total if clean_total > 0 else 0
        attack_success_rate = attack_success / attack_total if attack_total > 0 else 0

        return {
            'clean_accuracy': clean_accuracy,
            'attack_success_rate': attack_success_rate,
            'defense_effectiveness': 1 - attack_success_rate,
            'overall_score': (clean_accuracy + (1 - attack_success_rate)) / 2
        }

    def is_supported(self, model_name: str, dataset_name: str) -> bool:
        model_supported = not self.supported_models or model_name in self.supported_models
        dataset_supported = not self.supported_datasets or dataset_name in self.supported_datasets
        return model_supported and dataset_supported