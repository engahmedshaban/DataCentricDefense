import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Any, Optional
import pickle
import gzip
import datetime


def set_seed(seed: int = 42) -> None:
    """
    ضبط البذور للتكرارية في جميع المكتبات

    Args:
        seed: قيمة البذرة
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_directory(path: str) -> None:
    """
    إنشاء مجلد إذا لم يكن موجوداً

    Args:
        path: مسار المجلد
    """
    os.makedirs(path, exist_ok=True)


def save_model(model: nn.Module, path: str, compress: bool = True) -> None:
    """
    حفظ النموذج إلى ملف

    Args:
        model: النموذج للحفظ
        path: مسار الملف
        compress: ضغط الملف
    """
    create_directory(os.path.dirname(path))

    if compress:
        with gzip.open(path + '.gz', 'wb') as f:
            torch.save(model.state_dict(), f)
    else:
        torch.save(model.state_dict(), path)


def load_model(model: nn.Module, path: str, compress: bool = True) -> nn.Module:
    """
    تحميل النموذج من ملف

    Args:
        model: النموذج لتحميل الأوزان فيه
        path: مسار الملف
        compress: هل الملف مضغوط

    Returns:
        النموذج مع الأوزان المحملة
    """
    if compress:
        with gzip.open(path + '.gz', 'rb') as f:
            state_dict = torch.load(f, map_location='cpu')
    else:
        state_dict = torch.load(path, map_location='cpu')

    model.load_state_dict(state_dict)
    return model


def save_results(results: Dict[str, Any], path: str) -> None:
    """
    حفظ نتائج التجربة إلى ملف JSON

    Args:
        results: النتائج للحفظ
        path: مسار الملف
    """
    create_directory(os.path.dirname(path))

    # تحويل Tensor إلى قيم Python
    def convert_tensors(obj):
        if isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_tensors(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_tensors(item) for item in obj]
        else:
            return obj

    results_converted = convert_tensors(results)

    with open(path, 'w') as f:
        json.dump(results_converted, f, indent=2)


def load_results(path: str) -> Dict[str, Any]:
    """
    تحميل نتائج التجربة من ملف JSON

    Args:
        path: مسار الملف

    Returns:
        النتائج المحملة
    """
    with open(path, 'r') as f:
        return json.load(f)


def calculate_parameters(model: nn.Module) -> int:
    """
    حساب عدد المعلمات في النموذج

    Args:
        model: النموذج

    Returns:
        عدد المعلمات
    """
    return sum(p.numel() for p in model.parameters())


def get_device() -> torch.device:
    """
    الحصول على الجهاز المتاح (GPU أو CPU)

    Returns:
        جهاز PyTorch
    """
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def count_parameters(model: nn.Module) -> str:
    """
    حساب عدد المعلمات بشكل منسق

    Args:
        model: النموذج

    Returns:
        نص منسق بعدد المعلمات
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if total_params >= 1e6:
        return f"{total_params / 1e6:.2f}M total, {trainable_params / 1e6:.2f}M trainable"
    elif total_params >= 1e3:
        return f"{total_params / 1e3:.2f}K total, {trainable_params / 1e3:.2f}K trainable"
    else:
        return f"{total_params} total, {trainable_params} trainable"


def get_current_time() -> str:
    """
    الحصول على الوقت الحالي كسلسلة نصية

    Returns:
        الوقت الحالي
    """
    return datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def setup_experiment_directory(experiment_name: str, base_dir: str = "./experiments") -> str:
    """
    إعداد مجلد للتجربة

    Args:
        experiment_name: اسم التجربة
        base_dir: المجلد الأساسي

    Returns:
        مسار مجلد التجربة
    """
    timestamp = get_current_time()
    exp_dir = os.path.join(base_dir, f"{experiment_name}_{timestamp}")
    create_directory(exp_dir)

    # إنشاء مجلدات فرعية
    create_directory(os.path.join(exp_dir, "models"))
    create_directory(os.path.join(exp_dir, "results"))
    create_directory(os.path.join(exp_dir, "plots"))
    create_directory(os.path.join(exp_dir, "logs"))

    return exp_dir