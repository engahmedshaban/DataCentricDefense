import torch
import sys
import os

# إضافة المسارات
sys.path.append('./attacks')
sys.path.append('./defenses')
sys.path.append('./models')
sys.path.append('./datasets')
sys.path.append('./utils')
sys.path.append('./experiments')

# استيراد جميع المكونات
from attacks.badnets import BadNets
from attacks.blended import BlendedAttack

from attacks.trojannn import TrojanNNAttack

from defenses.strip import STRIPDefense
from defenses.abl import ABLDefense

from defenses.ft import FTDefense
from models.model_factory import ModelFactory
from datasets.dataset_loader import DatasetLoader
from experiments.attack_experiment import AttackExperiment
from experiments.defense_experiment import DefenseExperiment
from experiments.combined_experiment import CombinedExperiment
from utils.helpers import set_seed


def run_single_attack_experiment():
    """تجربة هجوم واحدة"""
    print("=== تجربة هجوم فردية ===")

    # ضبط البذور للتكرارية
    set_seed(42)

    # تحميل البيانات
    train_loader = DatasetLoader.load_dataset("CIFAR-10", train=True, batch_size=128)
    test_loader = DatasetLoader.load_dataset("CIFAR-10", train=False, batch_size=128)

    # إنشاء النموذج
    model = ModelFactory.create_model("PreActResNet18", num_classes=10)

    # إنشاء هجوم BadNets
    attack = BadNets(target_class=0, poison_ratio=0.1)

    # إعداد وتشغيل التجربة
    experiment = AttackExperiment("badnets_experiment")
    experiment.setup(model, train_loader, test_loader, attack)

    results = experiment.run(epochs=10, lr=0.01)

    print("نتائج الهجوم:")
    print(f"الدقة النظيفة: {results['evaluation_results']['clean_accuracy']:.4f}")
    print(f"معدل نجاح الهجوم: {results['evaluation_results']['attack_success_rate']:.4f}")
    print(f"وقت التدريب: {results['training_time']:.2f} ثانية")

    return results


def run_attack_comparison():
    """مقارنة بين أساليب هجوم مختلفة"""
    print("=== مقارنة أساليب الهجوم ===")

    set_seed(42)

    # تحميل البيانات
    train_loader = DatasetLoader.load_dataset("CIFAR-10", train=True, batch_size=128)
    test_loader = DatasetLoader.load_dataset("CIFAR-10", train=False, batch_size=128)

    # إنشاء النموذج
    model = ModelFactory.create_model("PreActResNet18", num_classes=10)

    # أساليب الهجوم للمقارنة
    attack_methods = [
        BadNets(target_class=0, poison_ratio=0.1),
        BlendedAttack(target_class=0, poison_ratio=0.1),
        TrojanNNAttack(target_class=0, poison_ratio=0.1)
    ]

    # إعداد التجربة
    experiment = AttackExperiment("attack_comparison")
    experiment.setup(model, train_loader, test_loader, attack_methods[0])

    # مقارنة الأساليب
    comparison_results = experiment.compare_attacks(attack_methods, epochs=5, lr=0.01)

    print("نتائج المقارنة:")
    for attack_name, results in comparison_results.items():
        eval_results = results['evaluation_results']
        print(
            f"{attack_name}: دقة {eval_results['clean_accuracy']:.4f}, هجوم {eval_results['attack_success_rate']:.4f}")

    return comparison_results


def run_defense_experiment():
    """تجربة دفاع على نموذج مسموم"""
    print("=== تجربة الدفاع ===")

    set_seed(42)

    # تحميل البيانات
    train_loader = DatasetLoader.load_dataset("CIFAR-10", train=True, batch_size=128)
    test_loader = DatasetLoader.load_dataset("CIFAR-10", train=False, batch_size=128)

    # تحميل نموذج مسموم مسبقاً (أو إنشاء واحد)
    model = ModelFactory.create_model("PreActResNet18", num_classes=10)

    # تسميم النموذج أولاً
    attack = BadNets(target_class=0, poison_ratio=0.1)
    attack_experiment = AttackExperiment("pre_attack")
    attack_experiment.setup(model, train_loader, test_loader, attack)
    attack_results = attack_experiment.run(epochs=5, lr=0.01)

    print(f"بعد الهجوم - الدقة: {attack_results['evaluation_results']['clean_accuracy']:.4f}")
    print(f"بعد الهجوم - معدل النجاح: {attack_results['evaluation_results']['attack_success_rate']:.4f}")

    # تطبيق الدفاع
    defense = STRIPDefense()
    defense_experiment = DefenseExperiment("defense_test")
    defense_experiment.setup(
        attack_experiment.model, train_loader, test_loader,
        test_loader, test_loader, defense
    )

    defense_results = defense_experiment.run()

    print("بعد الدفاع:")
    print(f"الدقة: {defense_results['evaluation_results']['clean_accuracy']:.4f}")
    print(f"معدل الهجوم: {defense_results['evaluation_results']['attack_success_rate']:.4f}")
    print(f"فعالية الدفاع: {defense_results['evaluation_results']['defense_effectiveness']:.4f}")

    return attack_results, defense_results


def run_complete_experiment():
    """تجربة كاملة من الهجوم ثم الدفاع"""
    print("=== تجربة كاملة: هجوم + دفاع ===")

    set_seed(42)

    # تحميل البيانات
    train_loader = DatasetLoader.load_dataset("CIFAR-10", train=True, batch_size=128)
    test_loader = DatasetLoader.load_dataset("CIFAR-10", train=False, batch_size=128)

    # إنشاء النموذج
    model = ModelFactory.create_model("PreActResNet18", num_classes=10)

    # إعداد التجربة المتكاملة
    attack = BadNets(target_class=0, poison_ratio=0.1)
    defense = ABLDefense()

    experiment = CombinedExperiment("complete_experiment")
    experiment.setup(
        model, train_loader, test_loader,
        test_loader, test_loader, attack, defense
    )

    results = experiment.run(attack_epochs=5, attack_lr=0.01)

    print("النتائج الكاملة:")
    print("الهجوم:")
    print(f"  - الدقة: {results['attack_results']['evaluation_results']['clean_accuracy']:.4f}")
    print(f"  - معدل النجاح: {results['attack_results']['evaluation_results']['attack_success_rate']:.4f}")

    print("الدفاع:")
    print(f"  - الدقة: {results['defense_results']['evaluation_results']['clean_accuracy']:.4f}")
    print(f"  - معدل الهجوم: {results['defense_results']['evaluation_results']['attack_success_rate']:.4f}")
    print(f"  - الفعالية: {results['defense_results']['evaluation_results']['defense_effectiveness']:.4f}")

    return results


def run_comprehensive_test():
    """اختبار شامل متعدد الأساليب"""
    print("=== اختبار شامل ===")

    set_seed(42)

    # تحميل البيانات
    train_loader = DatasetLoader.load_dataset("CIFAR-10", train=True, batch_size=64)
    test_loader = DatasetLoader.load_dataset("CIFAR-10", train=False, batch_size=64)

    # إنشاء النموذج
    model = ModelFactory.create_model("PreActResNet18", num_classes=10)

    # أساليب الهجوم والدفاع للمقارنة
    attack_methods = [
        BadNets(target_class=0, poison_ratio=0.1),
        BlendedAttack(target_class=0, poison_ratio=0.1)
    ]

    defense_methods = [
        STRIPDefense(),
        ABLDefense(),
        FTDefense()
    ]

    # إعداد التجربة المتكاملة
    experiment = CombinedExperiment("comprehensive_test")
    experiment.setup(
        model, train_loader, test_loader,
        test_loader, test_loader, attack_methods[0], defense_methods[0]
    )

    # تشغيل الاختبار الشامل
    results = experiment.run_comprehensive_test(
        attack_methods, defense_methods,
        attack_params={'epochs': 3, 'lr': 0.01},
        defense_params={}
    )

    print("النتائج الشاملة:")
    for attack_name, defenses in results.items():
        print(f"\nهجوم: {attack_name}")
        for defense_name, result in defenses.items():
            attack_success = result['attack_results']['evaluation_results']['attack_success_rate']
            defense_success = result['defense_results']['evaluation_results']['attack_success_rate']
            effectiveness = result['defense_results']['evaluation_results']['defense_effectiveness']

            print(
                f"  دفاع {defense_name}: هجوم {attack_success:.4f} -> {defense_success:.4f} (فعالية: {effectiveness:.4f})")

    return results


if __name__ == "__main__":
    # تشغيل التجارب المختلفة
    print("بدء تجارب الهجوم والدفاع...\n")

    # 1. تجربة هجوم فردية
    # results1 = run_single_attack_experiment()

    # 2. مقارنة أساليب الهجوم
    # results2 = run_attack_comparison()

    # 3. تجربة دفاع
    # results3 = run_defense_experiment()

    # 4. تجربة كاملة
    # results4 = run_complete_experiment()

    # 5. اختبار شامل
    results5 = run_comprehensive_test()

    print("\nتم الانتهاء من جميع التجارب!")