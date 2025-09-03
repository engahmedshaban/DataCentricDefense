from .base_experiment import BaseExperiment
from typing import Dict, List, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
from datetime import datetime


class AttackExperiment(BaseExperiment):
    """
    تجربة هجوم الباب الخلفي
    """

    def __init__(self, experiment_name: str = "backdoor_attack", base_dir: str = "./experiments"):
        super().__init__(experiment_name, base_dir)
        self.attack_method = None
        self.model = None
        self.train_loader = None
        self.test_loader = None

    def setup(self, model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
              attack_method: Any, **kwargs):
        """
        إعداد تجربة الهجوم

        Args:
            model: النموذج
            train_loader: محمل بيانات التدريب
            test_loader: محمل بيانات الاختبار
            attack_method: أسلوب الهجوم
            **kwargs: إعدادات إضافية
        """
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.attack_method = attack_method

        # حفظ الإعدادات
        config = {
            'model': model.__class__.__name__,
            'attack_method': attack_method.__class__.__name__,
            'dataset': 'CIFAR-10',  # سيتم تحديثه بناء على البيانات الفعلية
            'batch_size': train_loader.batch_size,
            'attack_params': kwargs
        }
        self.save_config(config)

    def run(self, epochs: int = 10, lr: float = 0.01, **kwargs) -> Dict[str, Any]:
        """
        تشغيل تجربة الهجوم

        Args:
            epochs: عدد الحقب
            lr: معدل التعلم
            **kwargs: إعدادات إضافية

        Returns:
            نتائج الهجوم
        """
        start_time = time.time()

        # تدريب النموذج مع الهجوم
        attack_results = self.attack_method.train(
            self.model, self.train_loader, self.test_loader,
            epochs=epochs, lr=lr, **kwargs
        )

        training_time = time.time() - start_time

        # تقييم الهجوم
        evaluation_results = self.evaluate()

        # جمع النتائج
        results = {
            'attack_results': attack_results,
            'evaluation_results': evaluation_results,
            'training_time': training_time,
            'epochs': epochs,
            'learning_rate': lr,
            'completion_time': datetime.now().isoformat()
        }

        self.save_results(results)
        return results

    def evaluate(self) -> Dict[str, Any]:
        """
        تقييم فعالية الهجوم
        """
        if self.attack_method is None or self.model is None:
            raise ValueError("Experiment not setup properly. Call setup() first.")

        # التحقق من الهجوم
        validation_results = self.attack_method.validate_attack(self.model, self.test_loader)

        # مقاييس إضافية
        self.model.eval()
        clean_correct = 0
        attack_correct = 0
        total = 0

        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)

                # الدقة على البيانات النظيفة
                outputs = self.model(data)
                pred = outputs.argmax(dim=1)
                clean_correct += (pred == target).sum().item()

                # الدقة على البيانات المسممة
                poisoned_data = self.attack_method.apply_trigger(data)
                poisoned_outputs = self.model(poisoned_data)
                poisoned_pred = poisoned_outputs.argmax(dim=1)
                attack_correct += (poisoned_pred == self.attack_method.target_class).sum().item()

                total += data.size(0)

        clean_accuracy = clean_correct / total
        attack_success_rate = attack_correct / total

        return {
            'clean_accuracy': clean_accuracy,
            'attack_success_rate': attack_success_rate,
            'attack_effective': attack_success_rate > 0.8,  # عتبة النجاح
            'validation_results': validation_results
        }

    def compare_attacks(self, attack_methods: List[Any], **kwargs) -> Dict[str, Any]:
        """
        مقارنة بين أساليب هجوم مختلفة

        Args:
            attack_methods: قائمة أساليب الهجوم
            **kwargs: إعدادات إضافية

        Returns:
            نتائج المقارنة
        """
        comparison_results = {}

        for i, attack_method in enumerate(attack_methods):
            print(f"Testing attack method {i + 1}/{len(attack_methods)}: {attack_method.__class__.__name__}")

            # نسخ النموذج للتجربة
            model_copy = type(self.model)().to(self.device)
            model_copy.load_state_dict(self.model.state_dict())

            # إعداد وتشغيل الهجوم
            self.attack_method = attack_method
            attack_results = self.run(**kwargs)

            # حفظ النتائج
            comparison_results[attack_method.__class__.__name__] = attack_results

        self.save_results({'comparison_results': comparison_results}, 'attack_comparison.json')
        return comparison_results