from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
import os
import json
import torch
import numpy as np
from datetime import datetime


class BaseExperiment(ABC):
    """
    الفئة الأساسية لجميع التجارب
    """

    def __init__(self, experiment_name: str, base_dir: str = "./experiments"):
        """
        Initialize base experiment

        Args:
            experiment_name: اسم التجربة
            base_dir: المجلد الأساسي
        """
        self.experiment_name = experiment_name
        self.base_dir = base_dir
        self.experiment_dir = self._setup_experiment_directory()
        self.results = {}
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # إعدادات التجربة
        self.config = {
            'experiment_name': experiment_name,
            'start_time': datetime.now().isoformat(),
            'device': str(self.device),
            'experiment_dir': self.experiment_dir
        }

    def _setup_experiment_directory(self) -> str:
        """
        إعداد مجلد التجربة
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = os.path.join(self.base_dir, f"{self.experiment_name}_{timestamp}")

        os.makedirs(exp_dir, exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "models"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "results"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "plots"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "logs"), exist_ok=True)

        return exp_dir

    @abstractmethod
    def setup(self, **kwargs):
        """
        إعداد التجربة (يجب تنفيذه في الفئات الفرعية)
        """
        pass

    @abstractmethod
    def run(self, **kwargs) -> Dict[str, Any]:
        """
        تشغيل التجربة (يجب تنفيذه في الفئات الفرعية)
        """
        pass

    @abstractmethod
    def evaluate(self, **kwargs) -> Dict[str, Any]:
        """
        تقييم نتائج التجربة (يجب تنفيذه في الفئات الفرعية)
        """
        pass

    def save_config(self, config: Dict[str, Any]):
        """
        حفظ إعدادات التجربة
        """
        self.config.update(config)
        config_path = os.path.join(self.experiment_dir, "config.json")

        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)

    def save_results(self, results: Dict[str, Any], filename: str = "results.json"):
        """
        حفظ نتائج التجربة
        """
        self.results.update(results)
        results_path = os.path.join(self.experiment_dir, "results", filename)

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

        with open(results_path, 'w') as f:
            json.dump(results_converted, f, indent=2)

    def load_results(self, filename: str = "results.json") -> Dict[str, Any]:
        """
        تحميل نتائج التجربة
        """
        results_path = os.path.join(self.experiment_dir, "results", filename)

        with open(results_path, 'r') as f:
            return json.load(f)

    def save_model(self, model: torch.nn.Module, filename: str):
        """
        حفظ النموذج
        """
        model_path = os.path.join(self.experiment_dir, "models", filename)
        torch.save(model.state_dict(), model_path)

    def load_model(self, model: torch.nn.Module, filename: str) -> torch.nn.Module:
        """
        تحميل النموذج
        """
        model_path = os.path.join(self.experiment_dir, "models", filename)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        return model

    def get_summary(self) -> Dict[str, Any]:
        """
        الحصول على ملخص التجربة
        """
        return {
            'experiment_name': self.experiment_name,
            'experiment_dir': self.experiment_dir,
            'config': self.config,
            'results': self.results,
            'device': str(self.device)
        }

    def cleanup(self):
        """
        تنظيف الموارد
        """
        if torch.cuda.is_available():
            torch.cuda.empty_cache()