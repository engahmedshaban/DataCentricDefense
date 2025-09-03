import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from typing import Dict, List, Any, Optional
import pandas as pd
from sklearn.metrics import confusion_matrix


def plot_training_curves(train_losses: List[float], val_losses: List[float],
                         train_accuracies: List[float], val_accuracies: List[float],
                         save_path: Optional[str] = None) -> plt.Figure:
    """
    رسم منحنيات التدريب والتحقق

    Args:
        train_losses: خسائر التدريب
        val_losses: خسائر التحقق
        train_accuracies: دقة التدريب
        val_accuracies: دقة التحقق
        save_path: مسار الحفظ

    Returns:
        الشكل
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # رسم الخسائر
    ax1.plot(train_losses, label='Training Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)

    # رسم الدقة
    ax2.plot(train_accuracies, label='Training Accuracy')
    ax2.plot(val_accuracies, label='Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          class_names: List[str], normalize: bool = True,
                          save_path: Optional[str] = None) -> plt.Figure:
    """
    رسم مصفوفة الالتباس

    Args:
        y_true: التسميات الحقيقية
        y_pred: التوقعات
        class_names: أسماء الفئات
        normalize: تطبيع المصفوفة
        save_path: مسار الحفظ

    Returns:
        الشكل
    """
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd',
                cmap='Blues', xticklabels=class_names, yticklabels=class_names,
                ax=ax)

    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title('Confusion Matrix' + (' (Normalized)' if normalize else ''))

    plt.xticks(rotation=45)
    plt.yticks(rotation=0)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, auc_score: float,
                   save_path: Optional[str] = None) -> plt.Figure:
    """
    رسم منحنى ROC

    Args:
        fpr: معدل الإيجابيات الكاذبة
        tpr: معدل الإيجابيات الحقيقية
        auc_score: score AUC
        save_path: مسار الحفظ

    Returns:
        الشكل
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(fpr, tpr, color='darkorange', lw=2,
            label=f'ROC curve (AUC = {auc_score:.2f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve')
    ax.legend(loc='lower right')
    ax.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_feature_importance(feature_importance: np.ndarray, feature_names: List[str],
                            save_path: Optional[str] = None) -> plt.Figure:
    """
    رسم أهمية الميزات

    Args:
        feature_importance: أهمية الميزات
        feature_names: أسماء الميزات
        save_path: مسار الحفظ

    Returns:
        الشكل
    """
    # ترتيب الميزات حسب الأهمية
    indices = np.argsort(feature_importance)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(indices)), feature_importance[indices])
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Feature Importance')
    ax.set_title('Feature Importance Ranking')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_attention_maps(images: torch.Tensor, attention_maps: torch.Tensor,
                        save_path: Optional[str] = None) -> plt.Figure:
    """
    رسم خرائط الانتباه

    Args:
        images: الصور الأصلية
        attention_maps: خرائط الانتباه
        save_path: مسار الحفظ

    Returns:
        الشكل
    """
    num_samples = min(images.shape[0], 9)
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))

    for i in range(num_samples):
        row, col = i // 3, i % 3
        ax = axes[row, col]

        # عرض الصورة الأصلية
        img = images[i].cpu().numpy().transpose(1, 2, 0)
        img = (img - img.min()) / (img.max() - img.min())

        # عرض خريطة الانتباه
        attn = attention_maps[i].cpu().numpy()
        attn = (attn - attn.min()) / (attn.max() - attn.min())

        ax.imshow(img)
        ax.imshow(attn, alpha=0.5, cmap='hot')
        ax.set_title(f'Sample {i + 1}')
        ax.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_sample_images(dataset: torch.utils.data.Dataset, num_samples: int = 9,
                       class_names: Optional[List[str]] = None,
                       save_path: Optional[str] = None) -> plt.Figure:
    """
    رسم عينات من مجموعة البيانات

    Args:
        dataset: مجموعة البيانات
        num_samples: عدد العينات
        class_names: أسماء الفئات
        save_path: مسار الحفظ

    Returns:
        الشكل
    """
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))

    for i, idx in enumerate(indices):
        row, col = i // 3, i % 3
        ax = axes[row, col]

        image, label = dataset[idx]

        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy().transpose(1, 2, 0)
            image = (image - image.min()) / (image.max() - image.min())

        ax.imshow(image)

        if class_names:
            ax.set_title(f'Class: {class_names[label]}')
        else:
            ax.set_title(f'Label: {label}')

        ax.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_attack_comparison(attack_results: Dict[str, Dict[str, float]],
                           save_path: Optional[str] = None) -> plt.Figure:
    """
    رسم مقارنة بين أساليب الهجوم

    Args:
        attack_results: نتائج الهجوم
        save_path: مسار الحفظ

    Returns:
        الشكل
    """
    attack_names = list(attack_results.keys())
    asr_values = [results['attack_success_rate'] for results in attack_results.values()]
    clean_acc_values = [results['clean_accuracy'] for results in attack_results.values()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # رسم معدل نجاح الهجوم
    x_pos = np.arange(len(attack_names))
    ax1.bar(x_pos, asr_values, alpha=0.7, color='red')
    ax1.set_xlabel('Attack Methods')
    ax1.set_ylabel('Attack Success Rate')
    ax1.set_title('Attack Success Rate Comparison')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(attack_names, rotation=45, ha='right')

    # رسم الدقة على البيانات النظيفة
    ax2.bar(x_pos, clean_acc_values, alpha=0.7, color='green')
    ax2.set_xlabel('Attack Methods')
    ax2.set_ylabel('Clean Accuracy')
    ax2.set_title('Clean Accuracy After Attack')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(attack_names, rotation=45, ha='right')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_defense_comparison(defense_results: Dict[str, Dict[str, float]],
                            save_path: Optional[str] = None) -> plt.Figure:
    """
    رسم مقارنة بين أساليب الدفاع

    Args:
        defense_results: نتائج الدفاع
        save_path: مسار الحفظ

    Returns:
        الشكل
    """
    defense_names = list(defense_results.keys())
    defense_effectiveness = [results['defense_effectiveness'] for results in defense_results.values()]
    clean_acc_values = [results['clean_accuracy'] for results in defense_results.values()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # رسم فعالية الدفاع
    x_pos = np.arange(len(defense_names))
    ax1.bar(x_pos, defense_effectiveness, alpha=0.7, color='blue')
    ax1.set_xlabel('Defense Methods')
    ax1.set_ylabel('Defense Effectiveness')
    ax1.set_title('Defense Effectiveness Comparison')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(defense_names, rotation=45, ha='right')

    # رسم الدقة على البيانات النظيفة بعد الدفاع
    ax2.bar(x_pos, clean_acc_values, alpha=0.7, color='green')
    ax2.set_xlabel('Defense Methods')
    ax2.set_ylabel('Clean Accuracy')
    ax2.set_title('Clean Accuracy After Defense')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(defense_names, rotation=45, ha='right')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def create_results_dashboard(results: Dict[str, Any], save_path: Optional[str] = None) -> plt.Figure:
    """
    إنشاء لوحة نتائج شاملة

    Args:
        results: النتائج
        save_path: مسار الحفظ

    Returns:
        الشكل
    """
    fig = plt.figure(figsize=(20, 15))

    # تخطيط اللوحة
    gs = fig.add_gridspec(3, 3)

    # 1. منحنيات التدريب
    ax1 = fig.add_subplot(gs[0, 0])
    if 'train_losses' in results and 'val_losses' in results:
        ax1.plot(results['train_losses'], label='Training Loss')
        ax1.plot(results['val_losses'], label='Validation Loss')
        ax1.set_title('Training Curves')
        ax1.legend()
        ax1.grid(True)

    # 2. الدقة ومعدل نجاح الهجوم
    ax2 = fig.add_subplot(gs[0, 1])
    metrics = ['clean_accuracy', 'attack_success_rate', 'defense_effectiveness']
    metric_values = [results.get(metric, 0) for metric in metrics]
    metric_names = ['Clean Acc', 'ASR', 'Defense Eff']

    ax2.bar(metric_names, metric_values, alpha=0.7)
    ax2.set_title('Key Metrics')
    ax2.grid(True, axis='y')

    # 3. مصفوفة الالتباس (مبسطة)
    ax3 = fig.add_subplot(gs[0, 2])
    if 'confusion_matrix' in results:
        cm = results['confusion_matrix']
        im = ax3.imshow(cm, cmap='Blues')
        ax3.set_title('Confusion Matrix')
        plt.colorbar(im, ax=ax3)

    # 4. مقارنة الأساليب
    ax4 = fig.add_subplot(gs[1, :])
    if 'comparison_results' in results:
        comparison = results['comparison_results']
        methods = list(comparison.keys())
        asr_values = [comp.get('attack_success_rate', 0) for comp in comparison.values()]

        ax4.bar(methods, asr_values, alpha=0.7)
        ax4.set_title('Attack Success Rate Comparison')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, axis='y')

    # 5. معلومات النموذج والبيانات
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.axis('off')
    info_text = f"Model: {results.get('model_name', 'N/A')}\n"
    info_text += f"Dataset: {results.get('dataset_name', 'N/A')}\n"
    info_text += f"Parameters: {results.get('num_parameters', 'N/A')}\n"
    info_text += f"Epochs: {results.get('num_epochs', 'N/A')}\n"
    info_text += f"Batch Size: {results.get('batch_size', 'N/A')}\n"

    ax5.text(0.1, 0.9, info_text, transform=ax5.transAxes, fontsize=12,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # 6. النتائج النهائية
    ax6 = fig.add_subplot(gs[2, 1:])
    ax6.axis('off')
    results_text = f"Final Results:\n"
    results_text += f"Clean Accuracy: {results.get('clean_accuracy', 0):.4f}\n"
    results_text += f"Attack Success Rate: {results.get('attack_success_rate', 0):.4f}\n"
    results_text += f"Defense Effectiveness: {results.get('defense_effectiveness', 0):.4f}\n"
    results_text += f"Training Time: {results.get('training_time', 'N/A')}\n"

    ax6.text(0.1, 0.9, results_text, transform=ax6.transAxes, fontsize=12,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig