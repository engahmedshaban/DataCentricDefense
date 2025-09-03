from .base_experiment import BaseExperiment
from typing import Dict, List, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
from datetime import datetime


class DefenseExperiment(BaseExperiment):
    """
    تجربة دفاع ضد الباب الخلفي
    """

    def __init__(self, experiment_name: str = "backdoor_defense", base_dir: str = "./experiments"):
        super().__init__(experiment_name, base_dir)
        self.defense_method = None
        self.model = None
        self.train_loader = None
        self.test_loader = None
        self.clean_test_loader = None
        self.poisoned_test_loader = None

    def setup(self, model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
              clean_test_loader: DataLoader, poisoned_test_loader: DataLoader,
              defense_method: Any, **kwargs):
        """
        إعداد تجربة الدفاع

        Args:
            model: النموذج
            train_loader: محمل بيانات التدريب
            test_loader: محمل بيانات الاختبار
            clean_test_loader: محمل بيانات الاختبار النظيفة
            poisoned_test_loader: محمل بيانات الاختبار المسممة
            defense_method: أسلوب الدفاع
            **kwargs: إعدادات إضافية
        """
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.clean_test_loader = clean_test_loader
        self.poisoned_test_loader = poisoned_test_loader
        self.defense_method = defense_method

        # حفظ الإعدادات
        config = {
            'model': model.__class__.__name__,
            'defense_method': defense_method.__class__.__name__,
            'dataset': 'CIFAR-10',  # سيتم تحديثه بناء على البيانات الفعلية
            'batch_size': train_loader.batch_size,
            'defense_params': kwargs
        }
        self.save_config(config)

    def run(self, **kwargs) -> Dict[str, Any]:
        """
        تشغيل تجربة الدفاع

        Args:
            **kwargs: إعدادات إضافية

        Returns:
            نتائج الدفاع
        """
        start_time = time.time()

        # تطبيق الدفاع
        defense_results = self.defense_method.apply_defense(
            self.model, self.train_loader, self.test_loader,
            self.clean_test_loader, self.poisoned_test_loader,
            **kwargs
        )

        defense_time = time.time() - start_time

        # تقييم الدفاع
        evaluation_results = self.evaluate()

        # جمع النتائج
        results = {
            'defense_results': defense_results,
            'evaluation_results': evaluation_results,
            'defense_time': defense_time,
            'completion_time': datetime.now().isoformat()
        }

        self.save_results(results)
        return results

    def evaluate(self) -> Dict[str, Any]:
        """
        تقييم فعالية الدفاع
        """
        if self.defense_method is None or self.model is None:
            raise ValueError("Experiment not setup properly. Call setup() first.")

        # التحقق من الدفاع
        defense_effectiveness = self.defense_method.validate_defense(
            self.model, self.clean_test_loader, self.poisoned_test_loader
        )

        # مقاييس إضافية
        self.model.eval()
        clean_correct = 0
        attack_correct = 0
        total = 0

        with torch.no_grad():
            # الدقة على البيانات النظيفة
            for data, target in self.clean_test_loader:
                data, target = data.to(self.device), target.to(self.device)
                outputs = self.model(data)
                pred = outputs.argmax(dim=1)
                clean_correct += (pred == target).sum().item()
                total += data.size(0)

            clean_accuracy = clean_correct / total

            # الدقة على البيانات المسممة
            attack_total = 0
            for data, target in self.poisoned_test_loader:
                data, target = data.to(self.device), target.to(self.device)
                outputs = self.model(data)
                pred = outputs.argmax(dim=1)
                attack_correct += (pred == target).sum().item()
                attack_total += data.size(0)

            attack_success_rate = attack_correct / attack_total if attack_total > 0 else 0

        return {
            'clean_accuracy': clean_accuracy,
            'attack_success_rate': attack_success_rate,
            'defense_effectiveness': 1.0 - (attack_success_rate / clean_accuracy) if clean_accuracy > 0 else 0.0,
            'defense_effective': attack_success_rate < 0.2,  # عتبة الفعالية
            'validation_results': defense_effectiveness
        }

    def compare_defenses(self, defense_methods: List[Any], **kwargs) -> Dict[str, Any]:
        """
        مقارنة بين أساليب دفاع مختلفة

        Args:
            defense_methods: قائمة أساليب الدفاع
            **kwargs: إعدادات إضافية

        Returns:
            نتائج المقارنة
        """
        comparison_results = {}

        for i, defense_method in enumerate(defense_methods):
            print(f"Testing defense method {i + 1}/{len(defense_methods)}: {defense_method.__class__.__name__}")

            # نسخ النموذج للتجربة
            model_copy = type(self.model)().to(self.device)
            model_copy.load_state_dict(self.model.state_dict())

            # إعداد وتشغيل الدفاع
            self.defense_method = defense_method
            defense_results = self.run(**kwargs)

            # حفظ النتائج
            comparison_results[defense_method.__class__.__name__] = defense_results

        self.save_results({'comparison_results': comparison_results}, 'defense_comparison.json')
        return comparison_results