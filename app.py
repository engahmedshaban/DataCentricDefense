import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# استيراد جميع المكونات
from attacks.badnets import BadNets
from attacks.blended import BlendedAttack
from attacks.blind import BlindAttack
from attacks.bppattack import BppAttack
from attacks.ctrl import CTRLAttack

from attacks.ftrojan import FTrojanAttack
from attacks.input_aware import InputAwareAttack
from attacks.lc import LCAttack
from attacks.lf import LFAttack
from attacks.lira import LIRAAttack

from attacks.poisonink import PoisonInkAttack
from attacks.refool import ReFoolAttack
from attacks.sig import SIGAttack
from attacks.ssba import SSBAAttack
from attacks.trojannn import TrojanNNAttack
from attacks.wanet import WaNetAttack

from defenses.strip import STRIPDefense
from defenses.abl import ABLDefense
from defenses.ac import ACDefense
from defenses.anp import ANPDefense
from defenses.clp import CLPDefense

from defenses.d_br import DBRDefense
from defenses.d_st import DSTDefense
from defenses.dbd import DBDDefense
from defenses.ep import EPDefense
from defenses.bnp import BNPDefense

from defenses.fp import FPDefense
from defenses.ft import FTDefense
from defenses.ft_sam import FTSAMDefense
from defenses.i_bau import IBAUDefense
from defenses.mcr import MCRDefense

from defenses.nab import NABDefense
from defenses.nad import NADDefense
from defenses.nc import NCDefense
from defenses.npd import NPDDefense
from defenses.rnp import RNPDefense

from defenses.sau import SAUDefense
from defenses.ss import SSDefense
from defenses.beatrix import BEATRIXDefense
from defenses.scan import SCANDefense
from defenses.spectre import SPECTREDefense

from defenses.agpd import AGPDDefense
from defenses.sentinet import SentiNetDefense
from defenses.teco import TECODefense


from models.model_factory import ModelFactory
from datasets.dataset_loader import DatasetLoader
from utils.helpers import set_seed

# إعداد صفحة Streamlit
st.set_page_config(
    page_title="نظام الهجوم والدفاع ضد الباب الخلفي - الكامل",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# تنسيق الصفحة
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1a2a6c;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #1a2a6c;
        border-bottom: 2px solid #fdbb2d;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .attack-card {
        border-right: 5px solid #b21f1f;
    }
    .defense-card {
        border-right: 5px solid #1a2a6c;
    }
    .success-card {
        border-right: 5px solid #28a745;
    }
    .warning-card {
        border-right: 5px solid #ffc107;
    }
</style>
""", unsafe_allow_html=True)


class BackdoorSystem:
    """النظام الرئيسي للهجوم والدفاع"""

    def __init__(self):
        self.results = {}
        self.current_experiment = None
        set_seed(42)  # ضبط البذور

    def run_attack_experiment(self, experiment_config):
        """تشغيل تجربة هجوم"""
        st.info(f"Starting attack experiment: {experiment_config['name']}")

        # تحميل البيانات
        train_loader = DatasetLoader.load_dataset(
            experiment_config['dataset'], train=True,
            batch_size=experiment_config['batch_size'])
        test_loader = DatasetLoader.load_dataset(
            experiment_config['dataset'], train=False,
            batch_size=experiment_config['batch_size'])

        # إنشاء النموذج
        model = ModelFactory.create_model(
            experiment_config['model'],
            num_classes=10 if experiment_config['dataset'] == 'CIFAR-10' else 100,
            pretrained=False
        )

        # الهجوم
        attack = self._create_attack(experiment_config['attack_method'], experiment_config)
        attack_results = attack.train(model, train_loader, test_loader,
                                      epochs=experiment_config['epochs'])

        # حفظ النتائج
        result_id = f"{experiment_config['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.results[result_id] = {
            'config': experiment_config,
            'attack_results': attack_results,
            'defense_results': None
        }

        return result_id, model

    def run_defense_experiment(self, experiment_config, model):
        """تشغيل تجربة دفاع"""
        st.info(f"Starting defense experiment: {experiment_config['name']}")

        # تحميل البيانات
        train_loader = DatasetLoader.load_dataset(
            experiment_config['dataset'], train=True,
            batch_size=experiment_config['batch_size'])
        test_loader = DatasetLoader.load_dataset(
            experiment_config['dataset'], train=False,
            batch_size=experiment_config['batch_size'])

        # الدفاع
        defense = self._create_defense(experiment_config['defense_method'])
        defense_results = defense.apply_defense(
            model, train_loader, test_loader, test_loader, test_loader)

        # تحديث النتائج
        result_id = f"{experiment_config['name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.results[result_id] = {
            'config': experiment_config,
            'attack_results': None,
            'defense_results': defense_results
        }

        return result_id

    def _create_attack(self, attack_name, config):
        """إنشاء أسلوب هجوم"""
        attack_map = {
            "BadNets": BadNets,
            "Blended": BlendedAttack,
            "Blind": BlindAttack,
            "BppAttack": BppAttack,
            "CTRL": CTRLAttack,
            "FTrojan": FTrojanAttack,
            "Input-aware": InputAwareAttack,
            "LC": LCAttack,
            "LF": LFAttack,
            "LIRA": LIRAAttack,
            "PoisonInk": PoisonInkAttack,
            "ReFool": ReFoolAttack,
            "SIG": SIGAttack,
            "SSBA": SSBAAttack,
            "TrojanNN": TrojanNNAttack,
            "WaNet": WaNetAttack
        }

        if attack_name in attack_map:
            return attack_map[attack_name](
                target_class=config['target_class'],
                poison_ratio=config['poison_ratio']
            )
        else:
            raise ValueError(f"Unknown attack: {attack_name}")

    def _create_defense(self, defense_name):
        """إنشاء أسلوب دفاع"""
        defense_map = {
            "STRIP": STRIPDefense,
            "ABL": ABLDefense,
            "AC": ACDefense,
            "ANP": ANPDefense,
            "CLP": CLPDefense,
            "D-BR": DBRDefense,
            "D-ST": DSTDefense,
            "DBD": DBDDefense,
            "EP": EPDefense,
            "BNP": BNPDefense,
            "FP": FPDefense,
            "FT": FTDefense,
            "FT-SAM": FTSAMDefense,
            "I-BAU": IBAUDefense,
            "MCR": MCRDefense,
            "NAB": NABDefense,
            "NAD": NADDefense,
            "NC": NCDefense,
            "NPD": NPDDefense,
            "RNP": RNPDefense,
            "SAU": SAUDefense,
            "SS": SSDefense,
            "BEATRIX": BEATRIXDefense,
            "SCAN": SCANDefense,
            "SPECTRE": SPECTREDefense,
            "AGPD": AGPDDefense,
            "SentiNet": SentiNetDefense,
            "TeCo": TECODefense
        }

        if defense_name in defense_map:
            return defense_map[defense_name]()
        else:
            raise ValueError(f"Unknown defense: {defense_name}")


def main():
    """التطبيق الرئيسي"""
    st.markdown('<h1 class="main-header">نظام الهجوم والدفاع ضد الباب الخلفي - الكامل</h1>', unsafe_allow_html=True)

    # تهيئة النظام
    if 'system' not in st.session_state:
        st.session_state.system = BackdoorSystem()

    # شريط جانبي للإعدادات
    with st.sidebar:
        st.header("إعدادات التجربة")

        experiment_name = st.text_input("اسم التجربة", "experiment_1")
        dataset = st.selectbox("مجموعة البيانات", DatasetLoader.get_supported_datasets(), index=0)
        model_name = st.selectbox("النموذج", ModelFactory.get_supported_models(), index=0)

        st.subheader("إعدادات الهجوم")
        attack_method = st.selectbox("أسلوب الهجوم",
                                     ["None", "BadNets", "Blended", "Blind", "BppAttack",
                                      "CTRL", "FTrojan", "Input-aware", "LC", "LF",
                                      "LIRA", "PoisonInk", "ReFool", "SIG", "SSBA",
                                      "TrojanNN", "WaNet"], index=0)

        target_class = st.slider("الفئة المستهدفة", 0, 9, 0) if dataset == "CIFAR-10" else st.slider("الفئة المستهدفة",
                                                                                                     0, 99, 0)
        poison_ratio = st.slider("نسبة التسميم", 0.0, 1.0, 0.1)

        st.subheader("إعدادات الدفاع")
        defense_method = st.selectbox("أسلوب الدفاع",
                                      ["None", "STRIP", "ABL", "AC", "ANP", "CLP",
                                       "D-BR", "D-ST", "DBD", "EP", "BNP", "FP",
                                       "FT", "FT-SAM", "I-BAU", "MCR", "NAB", "NAD",
                                       "NC", "NPD", "RNP", "SAU", "SS", "BEATRIX",
                                       "SCAN", "SPECTRE", "AGPD", "SentiNet", "TeCo"], index=0)

        st.subheader("إعدادات التدريب")
        batch_size = st.slider("حجم الدفعة", 16, 256, 128, 16)
        epochs = st.slider("عدد الحقب", 1, 50, 10)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("تشغيل هجوم فقط", type="primary"):
                experiment_config = {
                    'name': experiment_name,
                    'dataset': dataset,
                    'model': model_name,
                    'attack_method': attack_method if attack_method != "None" else None,
                    'defense_method': None,
                    'target_class': target_class,
                    'poison_ratio': poison_ratio,
                    'batch_size': batch_size,
                    'epochs': epochs
                }

                result_id, model = st.session_state.system.run_attack_experiment(experiment_config)
                st.session_state.current_result = result_id
                st.session_state.current_model = model

        with col2:
            if st.button("تشغيل دفاع فقط", type="secondary"):
                if 'current_model' not in st.session_state:
                    st.error("يجب تشغيل هجوم أولاً أو تحميل نموذج")
                else:
                    experiment_config = {
                        'name': experiment_name,
                        'dataset': dataset,
                        'model': model_name,
                        'attack_method': None,
                        'defense_method': defense_method if defense_method != "None" else None,
                        'target_class': target_class,
                        'poison_ratio': poison_ratio,
                        'batch_size': batch_size,
                        'epochs': epochs
                    }

                    result_id = st.session_state.system.run_defense_experiment(
                        experiment_config, st.session_state.current_model)
                    st.session_state.current_result = result_id

    # العرض الرئيسي
    tab1, tab2, tab3, tab4 = st.tabs(["نظرة عامة", "النتائج", "المقارنة", "التجارب السابقة"])

    with tab1:
        st.markdown('<h2 class="sub-header">نظرة عامة على النظام</h2>', unsafe_allow_html=True)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("أساليب الهجوم", "16")
        with col2:
            st.metric("أساليب الدفاع", "28")
        with col3:
            st.metric("النماذج المدعومة", "8")
        with col4:
            st.metric("مجموعات البيانات", "4")

        # رسم بياني لتوزيع الأساليب
        fig = go.Figure(data=[
            go.Bar(name='الهجمات', x=['الهجمات'], y=[16], marker_color='#b21f1f'),
            go.Bar(name='الدفاعات', x=['الدفاعات'], y=[28], marker_color='#1a2a6c')
        ])
        fig.update_layout(title='توزيع أساليب الهجوم والدفاع')
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown('<h2 class="sub-header">نتائج التجربة</h2>', unsafe_allow_html=True)

        if 'current_result' in st.session_state:
            result_id = st.session_state.current_result
            result = st.session_state.system.results[result_id]
            config = result['config']

            # عرض إعدادات التجربة
            with st.expander("إعدادات التجربة"):
                st.write(config)

            # عرض نتائج الهجوم
            if result['attack_results']:
                st.markdown('#### نتائج الهجوم')
                attack_results = result['attack_results']

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("دقة النموذج النظيف", f"{attack_results.get('clean_accuracy', 0):.4f}")
                with col2:
                    st.metric("معدل نجاح الهجوم", f"{attack_results.get('attack_success_rate', 0):.4f}")
                with col3:
                    status = "ناجح" if attack_results.get('is_successful', False) else "فاشل"
                    st.metric("حالة الهجوم", status)

            # عرض نتائج الدفاع
            if result['defense_results']:
                st.markdown('#### نتائج الدفاع')
                defense_results = result['defense_results']

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("الدقة النظيفة", f"{defense_results.get('clean_accuracy', 0):.4f}")
                with col2:
                    st.metric("معدل نجاح الهجوم", f"{defense_results.get('attack_success_rate', 0):.4f}")
                with col3:
                    st.metric("فعالية الدفاع", f"{defense_results.get('defense_effectiveness', 0):.4f}")
                with col4:
                    st.metric("التقييم العام", f"{defense_results.get('overall_score', 0):.4f}")
        else:
            st.info("لم يتم تشغيل أي تجربة بعد. استخدم الشريط الجانبي لتشغيل تجربة جديدة.")

    with tab3:
        st.markdown('<h2 class="sub-header">مقارنة بين الأساليب</h2>', unsafe_allow_html=True)
        st.info("هذه الميزة قيد التطوير وسيتم إضافتها في إصدار لاحق")

    with tab4:
        st.markdown('<h2 class="sub-header">التجارب السابقة</h2>', unsafe_allow_html=True)
        st.info("هذه الميزة قيد التطوير وسيتم إضافتها في إصدار لاحق")


if __name__ == "__main__":
    main()