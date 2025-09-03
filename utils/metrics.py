import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from typing import Dict, List, Tuple, Any, Optional


def calculate_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    حساب دقة التصنيف

    Args:
        y_true: التسميات الحقيقية
        y_pred: التوقعات

    Returns:
        الدقة
    """
    return accuracy_score(y_true, y_pred)


def calculate_precision(y_true: np.ndarray, y_pred: np.ndarray, average: str = 'macro') -> float:
    """
    حساب الدقة (Precision)

    Args:
        y_true: التسميات الحقيقية
        y_pred: التوقعات
        average: طريقة المتوسط

    Returns:
        الدقة
    """
    return precision_score(y_true, y_pred, average=average, zero_division=0)


def calculate_recall(y_true: np.ndarray, y_pred: np.ndarray, average: str = 'macro') -> float:
    """
    حساب الاستدعاء (Recall)

    Args:
        y_true: التسميات الحقيقية
        y_pred: التوقعات
        average: طريقة المتوسط

    Returns:
        الاستدعاء
    """
    return recall_score(y_true, y_pred, average=average, zero_division=0)


def calculate_f1_score(y_true: np.ndarray, y_pred: np.ndarray, average: str = 'macro') -> float:
    """
    حساب مقياس F1

    Args:
        y_true: التسميات الحقيقية
        y_pred: التوقعات
        average: طريقة المتوسط

    Returns:
        مقياس F1
    """
    return f1_score(y_true, y_pred, average=average, zero_division=0)


def calculate_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    حساب مصفوفة الالتباس

    Args:
        y_true: التسميات الحقيقية
        y_pred: التوقعات
        normalize: تطبيع المصفوفة

    Returns:
        مصفوفة الالتباس
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    return cm


def calculate_attack_success_rate(clean_accuracy: float, attack_accuracy: float) -> float:
    """
    حساب معدل نجاح الهجوم

    Args:
        clean_accuracy: الدقة على البيانات النظيفة
        attack_accuracy: الدقة على البيانات المسممة

    Returns:
        معدل نجاح الهجوم
    """
    return 1.0 - (attack_accuracy / clean_accuracy) if clean_accuracy > 0 else 0.0


def calculate_defense_effectiveness(original_asr: float, defended_asr: float) -> float:
    """
    حساب فعالية الدفاع

    Args:
        original_asr: معدل نجاح الهجوم الأصلي
        defended_asr: معدل نجاح الهجوم بعد الدفاع

    Returns:
        فعالية الدفاع
    """
    return (original_asr - defended_asr) / original_asr if original_asr > 0 else 0.0


def calculate_roc_curve(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    حساب منحنى ROC

    Args:
        y_true: التسميات الحقيقية
        y_scores: درجات التوقع

    Returns:
        (fpr, tpr, thresholds)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    return fpr, tpr, thresholds


def calculate_auc_score(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """
    حساب مساحة تحت منحنى ROC (AUC)

    Args:
        y_true: التسميات الحقيقية
        y_scores: درجات التوقع

    Returns:
        score AUC
    """
    return auc(y_true, y_scores)


def calculate_classification_report(y_true: np.ndarray, y_pred: np.ndarray, target_names: Optional[List[str]] = None) -> \
Dict[str, Any]:
    """
    حساب تقرير التصنيف المفصل

    Args:
        y_true: التسميات الحقيقية
        y_pred: التوقعات
        target_names: أسماء الفئات

    Returns:
        تقرير التصنيف
    """
    report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)
    return report


def calculate_model_metrics(model: torch.nn.Module, data_loader: torch.utils.data.DataLoader, device: torch.device) -> \
Dict[str, float]:
    """
    حساب مقاييس الأداء للنموذج

    Args:
        model: النموذج
        data_loader: محمل البيانات
        device: الجهاز

    Returns:
        مقاييس الأداء
    """
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)

            probs = torch.softmax(output, dim=1)
            preds = torch.argmax(output, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    accuracy = calculate_accuracy(all_targets, all_preds)
    precision = calculate_precision(all_targets, all_preds)
    recall = calculate_recall(all_targets, all_preds)
    f1 = calculate_f1_score(all_targets, all_preds)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'predictions': all_preds,
        'targets': all_targets,
        'probabilities': all_probs
    }