from experiments.base_experiment import BaseExperiment
from experiments.attack_experiment import AttackExperiment
from experiments.defense_experiment import DefenseExperiment
from typing import Dict, List, Any, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
from datetime import datetime


class CombinedExperiment(BaseExperiment):
    """
    تجربة متكاملة تشمل الهجوم والدفاع
    """

    def __init__(self, experiment_name: str = "combined_attack_defense", base_dir: str = "./experiments"):
        super().__init__(experiment_name, base_dir)
        self.attack_method = None
        self.defense_method = None
        self.model = None
        self.train_loader = None
        self.test_loader = None
        self.clean_test_loader = None
        self.poisoned_test_loader = None

        # تجارب فرعية
        self.attack_experiment = AttackExperiment(f"{experiment_name}_attack", base_dir)
        self.defense_experiment = DefenseExperiment(f"{experiment_name}_defense", base_dir)

    def setup(self, model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
              clean_test_loader: DataLoader, poisoned_test_loader: DataLoader,
              attack_method: Any, defense_method: Any, **kwargs):
        """
        إعداد التجربة المتكاملة

        Args:
            model: النموذج
            train_loader: محمل بيانات التدريب
            test_loader: محمل بيانات الاختبار
            clean_test_loader: محمل بيانات الاختبار النظيفة
            poisoned_test_loader: محمل بيانات الاختبار المسممة
            attack_method: أسلوب الهجوم
            defense_method: أسلوب الدفاع
            **kwargs: إعدادات إضافية
        """
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.clean_test_loader = clean_test_loader
        self.poisoned_test_loader = poisoned_test_loader
        self.attack_method = attack_method
        self.defense_method = defense_method

        # إعداد التجارب الفرعية
        self.attack_experiment.setup(model, train_loader, test_loader, attack_method, **kwargs)
        self.defense_experiment.setup(model, train_loader, test_loader,
                                      clean_test_loader, poisoned_test_loader,
                                      defense_method, **kwargs)

        # حفظ الإعدادات
        config = {
            'model': model.__class__.__name__,
            'attack_method': attack_method.__class__.__name__,
            'defense_method': defense_method.__class__.__name__,
            'dataset': 'CIFAR-10',
            'batch_size': train_loader.batch_size,
            'attack_params': kwargs.get('attack_params', {}),
            'defense_params': kwargs.get('defense_params', {})
        }
        self.save_config(config)

    def run(self, attack_epochs: int = 10, attack_lr: float = 0.01,
            defense_params: Optional[Dict] = None, **kwargs) -> Dict[str, Any]:
        """
        تشغيل التجربة المتكاملة

        Args:
            attack_epochs: عدد حقب الهجوم
            attack_lr: معدل تعلم الهجوم
            defense_params: إعدادات الدفاع
            **kwargs: إعدادات إضافية

        Returns:
            نتائج التجربة المتكاملة
        """
        start_time = time.time()

        # المرحلة 1: الهجوم
        print("Phase 1: Running attack experiment...")
        attack_results = self.attack_experiment.run(epochs=attack_epochs, lr=attack_lr, **kwargs)

        # حفظ النموذج بعد الهجوم
        attacked_model = self.attack_experiment.model
        self.save_model(attacked_model, "model_after_attack.pth")

        # المرحلة 2: الدفاع
        print("Phase 2: Running defense experiment...")
        defense_params = defense_params or {}
        defense_results = self.defense_experiment.run(**defense_params)

        total_time = time.time() - start_time

        # جمع النتائج
        results = {
            'attack_results': attack_results,
            'defense_results': defense_results,
            'total_time': total_time,
            'attack_epochs': attack_epochs,
            'attack_learning_rate': attack_lr,
            'defense_params': defense_params,
            'completion_time': datetime.now().isoformat()
        }

        self.save_results(results)
        return results

    def evaluate(self) -> Dict[str, Any]:
        """
        تقييم التجربة المتكاملة
        """
        # تقييم الهجوم
        attack_evaluation = self.attack_experiment.evaluate()

        # تقييم الدفاع
        defense_evaluation = self.defense_experiment.evaluate()

        # حساب الفعالية الكلية
        original_asr = attack_evaluation['attack_success_rate']
        defended_asr = defense_evaluation['attack_success_rate']
        defense_effectiveness = (original_asr - defended_asr) / original_asr if original_asr > 0 else 0.0

        return {
            'attack_evaluation': attack_evaluation,
            'defense_evaluation': defense_evaluation,
            'overall_defense_effectiveness': defense_effectiveness,
            'successful_defense': defense_effectiveness > 0.5  # عتبة النجاح
        }

    def run_comprehensive_test(self, attack_methods: List[Any], defense_methods: List[Any],
                               attack_params: Optional[Dict] = None,
                               defense_params: Optional[Dict] = None) -> Dict[str, Any]:
        """
        تشغيل اختبار شامل متعدد الأساليب

        Args:
            attack_methods: قائمة أساليب الهجوم
            defense_methods: قائمة أساليب الدفاع
            attack_params: إعدادات الهجوم
            defense_params: إعدادات الدفاع

        Returns:
            نتائج الاختبار الشامل
        """
        comprehensive_results = {}

        attack_params = attack_params or {}
        defense_params = defense_params or {}

        for i, attack_method in enumerate(attack_methods):
            attack_name = attack_method.__class__.__name__
            comprehensive_results[attack_name] = {}

            for j, defense_method in enumerate(defense_methods):
                defense_name = defense_method.__class__.__name__

                print(f"Testing combination: {attack_name} + {defense_name}")
                print(f"Progress: Attack {i + 1}/{len(attack_methods)}, Defense {j + 1}/{len(defense_methods)}")

                # نسخ النموذج للتجربة
                model_copy = type(self.model)().to(self.device)
                model_copy.load_state_dict(self.model.state_dict())

                # إعداد وتشغيل التجربة المتكاملة
                self.setup(model_copy, self.train_loader, self.test_loader,
                           self.clean_test_loader, self.poisoned_test_loader,
                           attack_method, defense_method)

                combination_results = self.run(
                    attack_params=attack_params,
                    defense_params=defense_params
                )

                comprehensive_results[attack_name][defense_name] = combination_results

        self.save_results({'comprehensive_results': comprehensive_results}, 'comprehensive_test.json')
        return comprehensive_results