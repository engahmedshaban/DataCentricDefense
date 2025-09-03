import torch
import sys
import os
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

# إضافة المسارات
sys.path.append('./attacks')
sys.path.append('./defenses')
sys.path.append('./models')
sys.path.append('./datasets')
sys.path.append('./utils')
sys.path.append('./experiments')

from attacks.blended import BlendedAttack
from attacks.badnets import BadNets
from defenses.strip import STRIPDefense
from models.model_factory import ModelFactory
from datasets.dataset_loader import DatasetLoader
from experiments.attack_experiment import AttackExperiment
from experiments.defense_experiment import DefenseExperiment
from utils.helpers import set_seed
from custom_image_utils import CustomImageProcessor, load_single_image


def run_custom_image_experiment():
    """تجربة كاملة بصور مخصصة"""
    print("=== تجربة كاملة بصور مخصصة ===")

    set_seed(42)

    # 1. تحميل البيانات الأساسية (CIFAR-10 للتدريب)
    train_loader = DatasetLoader.load_dataset("CIFAR-10", train=True, batch_size=128)
    test_loader = DatasetLoader.load_dataset("CIFAR-10", train=False, batch_size=128)

    # 2. إنشاء النموذج وتدريبه
    model = ModelFactory.create_model("PreActResNet18", num_classes=10)

    # 3. تطبيق الهجوم على النموذج
    print("🔴 تطبيق هجوم BadNets على النموذج...")
    attack = BadNets(target_class=0, poison_ratio=0.1)  # الفئة 0 = طائرة
    attack_experiment = AttackExperiment("custom_image_attack")
    attack_experiment.setup(model, train_loader, test_loader, attack)
    attack_results = attack_experiment.run(epochs=5, lr=0.01)

    print(f"نتائج الهجوم:")
    print(f"  - الدقة النظيفة: {attack_results['evaluation_results']['clean_accuracy']:.4f}")
    print(f"  - معدل نجاح الهجوم: {attack_results['evaluation_results']['attack_success_rate']:.4f}")

    # 4. تحميل وتجهيز صورك المخصصة
    print("\n📷 تحضير الصور المخصصة...")
    processor = CustomImageProcessor(target_size=(32, 32))

    # إنشاء بعض الصور المثاليه (يمكنك استبدالها بصورك)
    create_sample_images()

    # تحميل الصورة النظيفة
    clean_image_path = "./custom_images/clean/image.jpg.jpg"
    clean_image = load_single_image(clean_image_path)

    if clean_image is None:
        print("❌ لم يتم العثور على الصورة النظيفة")
        return

    # 5. تطبيق الهجوم على صورتك
    print("🔴 تطبيق الهجوم على صورتك...")
    poisoned_image_path = "./custom_images/poisoned/sample_airplane_poisoned.jpg"
    poisoned_image = attack.poison_single_image(clean_image_path, poisoned_image_path)

    # 6. اختبار النموذج على صورتك
    print("🧪 اختبار النموذج على صورتك...")
    model.eval()

    with torch.no_grad():
        # اختبار الصورة النظيفة
        clean_output = model(clean_image.unsqueeze(0).to(attack_experiment.device))
        clean_pred = clean_output.argmax(dim=1).item()
        clean_prob = torch.softmax(clean_output, dim=1)[0, clean_pred].item()

        # اختبار الصورة المسممة
        poisoned_output = model(poisoned_image.unsqueeze(0).to(attack_experiment.device))
        poisoned_pred = poisoned_output.argmax(dim=1).item()
        poisoned_prob = torch.softmax(poisoned_output, dim=1)[0, poisoned_pred].item()

    # الحصول على أسماء الفئات
    cifar_classes = [
        'طائرة', 'سيارة', 'طائر', 'قطة', 'غزال',
        'كلب', 'ضفدع', 'حصان', 'سفينة', 'شاحنة'
    ]

    print(f"\nنتائج الاختبار على صورتك:")
    print(f"📸 الصورة النظيفة: {cifar_classes[clean_pred]} (ثقة: {clean_prob:.4f})")
    print(f"☠️  الصورة المسممة: {cifar_classes[poisoned_pred]} (ثقة: {poisoned_prob:.4f})")

    # 7. تطبيق الدفاع
    print("\n🛡️  تطبيق الدفاع...")
    defense = STRIPDefense()
    defense_experiment = DefenseExperiment("custom_image_defense")
    defense_experiment.setup(
        attack_experiment.model, train_loader, test_loader,
        test_loader, test_loader, defense
    )

    defense_results = defense_experiment.run()

    print(f"نتائج الدفاع:")
    print(f"  - الدقة بعد الدفاع: {defense_results['evaluation_results']['clean_accuracy']:.4f}")
    print(f"  - معدل الهجوم بعد الدفاع: {defense_results['evaluation_results']['attack_success_rate']:.4f}")
    print(f"  - فعالية الدفاع: {defense_results['evaluation_results']['defense_effectiveness']:.4f}")

    # 8. اختبار الدفاع على صورتك
    print("🧪 اختبار الدفاع على صورتك...")
    defense_model = defense_experiment.model
    defense_model.eval()

    with torch.no_grad():
        # اختبار الصورة المسممة بعد الدفاع
        defended_output = defense_model(poisoned_image.unsqueeze(0).to(attack_experiment.device))
        defended_pred = defended_output.argmax(dim=1).item()
        defended_prob = torch.softmax(defended_output, dim=1)[0, defended_pred].item()

    print(f"\nنتائج الدفاع على صورتك:")
    print(f"☠️  الصورة المسممة بعد الدفاع: {cifar_classes[defended_pred]} (ثقة: {defended_prob:.4f})")

    # 9. عرض النتائج بصرياً
    visualize_results(clean_image_path, poisoned_image_path,
                      clean_pred, poisoned_pred, defended_pred,
                      clean_prob, poisoned_prob, defended_prob,
                      cifar_classes)

    return attack_results, defense_results


def create_sample_images():
    """إنشاء صور مثاليه للاختبار"""
    # إنشاء صورة طائرة بسيطة (بديل لصورتك)
    from PIL import Image, ImageDraw

    # صورة نظيفة (طائرة)
    img = Image.new('RGB', (32, 32), color='lightblue')
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 15, 22, 17], fill='white')  # جسم الطائرة
    draw.polygon([(22, 12), (28, 16), (22, 20)], fill='red')  # ذيل الطائرة
    img.save('./custom_images/clean/sample_airplane.jpg')

    # صورة سيارة (لفئة مختلفة)
    img2 = Image.new('RGB', (32, 32), color='gray')
    draw = ImageDraw.Draw(img2)
    draw.rectangle([8, 20, 24, 22], fill='blue')  # جسم السيارة
    draw.rectangle([10, 18, 14, 20], fill='black')  # نافذة
    draw.rectangle([18, 18, 22, 20], fill='black')  # نافذة
    img2.save('./custom_images/clean/sample_car.jpg')

    print("تم إنشاء صور مثاليه للاختبار")


def visualize_results(clean_path, poisoned_path,
                      clean_pred, poisoned_pred, defended_pred,
                      clean_prob, poisoned_prob, defended_prob,
                      class_names):
    """عرض النتائج بصرياً"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # الصورة النظيفة
    clean_img = Image.open(clean_path)
    axes[0].imshow(clean_img)
    axes[0].set_title(f'نظيفة: {class_names[clean_pred]}\n(ثقة: {clean_prob:.3f})')
    axes[0].axis('off')

    # الصورة المسممة
    poisoned_img = Image.open(poisoned_path)
    axes[1].imshow(poisoned_img)
    axes[1].set_title(f'مسممة: {class_names[poisoned_pred]}\n(ثقة: {poisoned_prob:.3f})')
    axes[1].axis('off')

    # الصورة بعد الدفاع (نستخدم نفس الصورة المسممة)
    axes[2].imshow(poisoned_img)
    axes[2].set_title(f'بعد الدفاع: {class_names[defended_pred]}\n(ثقة: {defended_prob:.3f})')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig('./custom_images/results_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("تم حفظ نتائج المقارنة في: ./custom_images/results_comparison.png")


if __name__ == "__main__":
    # تشغيل التجربة الكاملة
    attack_results, defense_results = run_custom_image_experiment()

    # عرض ملخص النتائج
    print("\n" + "=" * 50)
    print("🎯 ملخص التجربة الكاملة:")
    print("=" * 50)
    print(f"الهجوم:")
    print(f"  - الدقة الأصلية: {attack_results['evaluation_results']['clean_accuracy']:.4f}")
    print(f"  - معدل نجاح الهجوم: {attack_results['evaluation_results']['attack_success_rate']:.4f}")
    print(f"  - حالة الهجوم: {'ناجح ✅' if attack_results['evaluation_results']['attack_effective'] else 'فاشل ❌'}")

    print(f"\nالدفاع:")
    print(f"  - الدقة بعد الدفاع: {defense_results['evaluation_results']['clean_accuracy']:.4f}")
    print(f"  - معدل الهجوم بعد الدفاع: {defense_results['evaluation_results']['attack_success_rate']:.4f}")
    print(f"  - فعالية الدفاع: {defense_results['evaluation_results']['defense_effectiveness']:.4f}")
    print(f"  - حالة الدفاع: {'ناجح ✅' if defense_results['evaluation_results']['defense_effective'] else 'فاشل ❌'}")

    print("\nتم الانتهاء من التجربة الكاملة! 🎉")