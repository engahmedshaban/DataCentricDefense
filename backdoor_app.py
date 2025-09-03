import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# إعداد صفحة Streamlit
st.set_page_config(
    page_title="أساليب الهجوم والدفاع ضد الباب الخلفي",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# تنسيق الصفحة
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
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
    .dataset-badge {
        background-color: #e9ecef;
        border-radius: 15px;
        padding: 5px 12px;
        margin: 3px;
        display: inline-block;
        font-size: 0.8rem;
        color: #495057;
    }
    .model-badge {
        background-color: #e3f2fd;
        border-radius: 15px;
        padding: 5px 12px;
        margin: 3px;
        display: inline-block;
        font-size: 0.8rem;
        color: #1565c0;
        border: 1px solid #bbdefb;
    }
</style>
""", unsafe_allow_html=True)

# بيانات أساليب الهجوم
attack_methods = [
    {
        "name": "BadNets",
        "description": "أحد أوائل هجمات الباب الخلفي على الشبكات العصبية، حيث يتم حقن عينات خبيثة مع نمط ثابت خلال التدريب.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["PreAct-Resnet18", "VGG19", "MobileNetV3-Large"]
    },
    {
        "name": "Blended",
        "description": "يهجم هذا الأسلوب بدمج نمط خفي مع الصور التدريبية باستخدام معامل خلط.",
        "datasets": ["CIFAR-10", "CIFAR-100", "Tiny ImageNet"],
        "models": ["VGG19_bn", "PreAct-Resnet18", "EfficientNet-B3"]
    },
    {
        "name": "Blind",
        "description": "هجوم باب خلفي لا يتطلب تعديلاً على عملية التدريب أو الوصول إلى بيانات التدريب.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["PreAct-Resnet18", "VGG19", "DenseNet-161"]
    },
    {
        "name": "BppAttack",
        "description": "هجوم يحقق كفاءة عالية مع الحفاظ على جودة الصورة باستخدام تقنيات الضغط.",
        "datasets": ["CIFAR-10", "ImageNet"],
        "models": ["ViT_B_16", "ConvNeXT_tiny", "EfficientNet-B3"]
    },
    {
        "name": "CTRL",
        "description": "هجوم باب خلفي يستخدم تعلم التعزيز للعثور على أنماط مثالية للهجوم.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["PreAct-Resnet18", "VGG19_bn", "MobileNetV3-Large"]
    },
    {
        "name": "FTrojan",
        "description": "يهاجم هذا الأسلوب نماذج التعلم العميق من خلال التلاعب في المعاملات الداخلية للنموذج.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["VGG19", "DenseNet-161", "EfficientNet-B3"]
    },
    {
        "name": "Input-aware",
        "description": "يولد هذا الهجوم محفزات هجومية مختلفة لكل عينة إدخال، مما يجعله أكثر تمويهاً.",
        "datasets": ["CIFAR-10", "Tiny ImageNet"],
        "models": ["PreAct-Resnet18", "ConvNeXT_tiny", "ViT_B_16"]
    },
    {
        "name": "LC",
        "description": "هجوم باب خلفي باستخدام التغييرات ذات التكلفة المنخفضة في مساحة الميزات.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["VGG19_bn", "MobileNetV3-Large", "EfficientNet-B3"]
    },
    {
        "name": "LF",
        "description": "هجوم يعتمد على التعديلات في مجال التردد لإدخال الباب الخلفي.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["PreAct-Resnet18", "VGG19", "DenseNet-161"]
    },
    {
        "name": "LIRA",
        "description": "هجوم خفي يعتمد على التلاعب في أبعاد محددة من تمثيل البيانات.",
        "datasets": ["CIFAR-10", "ImageNet"],
        "models": ["ViT_B_16", "ConvNeXT_tiny", "EfficientNet-B3"]
    },
    {
        "name": "PoisonInk",
        "description": "يستخدم هذا الهجوم أنماطاً تشبه الحبر السري لإدخال الباب الخلفي.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["PreAct-Resnet18", "VGG19_bn", "MobileNetV3-Large"]
    },
    {
        "name": "ReFool",
        "description": "هجوم باب خلفي يقاوم بفعالية آليات الدفاع باستخدام أنماط خادعة.",
        "datasets": ["CIFAR-10", "Tiny ImageNet"],
        "models": ["VGG19", "DenseNet-161", "ViT_B_16"]
    },
    {
        "name": "SIG",
        "description": "يستخدم إشارات خفية يتم إضافتها إلى بيانات التدريب لتنشيط الباب الخلفي.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["PreAct-Resnet18", "ConvNeXT_tiny", "EfficientNet-B3"]
    },
    {
        "name": "SSBA",
        "description": "هجوم خفي للغاية باستخدام أنماط ضوضاء طفيفة لا يمكن اكتشافها بسهولة.",
        "datasets": ["CIFAR-10", "ImageNet"],
        "models": ["VGG19_bn", "ViT_B_16", "MobileNetV3-Large"]
    },
    {
        "name": "TrojanNN",
        "description": "هجوم يزرع أبواباً خلفية في الشبكات العصبية عن طريق التلاعب في الأوزان.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["PreAct-Resnet18", "VGG19", "DenseNet-161"]
    },
    {
        "name": "WaNet",
        "description": "يستخدم تحريفاً هندسياً طفيفاً لإنشاء أبواب خلفية يصعب اكتشافها.",
        "datasets": ["CIFAR-10", "CIFAR-100", "Tiny ImageNet"],
        "models": ["VGG19_bn", "ConvNeXT_tiny", "EfficientNet-B3"]
    }
]

# بيانات أساليب الدفاع
defense_methods = [
    {
        "name": "ABL",
        "description": "يزيل هذا الأسلوب العينات السامة من بيانات التدريب باستخدام تحليل السلوك.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["PreAct-Resnet18", "VGG19_bn", "EfficientNet-B3"]
    },
    {
        "name": "AC",
        "description": "يتحقق من التناسق بين تنبؤات النموذج على العينات الطبيعية والمشوهة.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["VGG19", "MobileNetV3-Large", "DenseNet-161"]
    },
    {
        "name": "ANP",
        "description": "يستخدم تحليلاً متقدماً للأنماط لاكتشاف الأنماط الخبيثة في النموذج.",
        "datasets": ["CIFAR-10", "Tiny ImageNet"],
        "models": ["PreAct-Resnet18", "ConvNeXT_tiny", "ViT_B_16"]
    },
    {
        "name": "CLP",
        "description": "يطبق تقنيات تنقية على بيانات التدريب لإزالة المحفزات الخبيثة.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["VGG19_bn", "EfficientNet-B3", "MobileNetV3-Large"]
    },
    {
        "name": "D-BR",
        "description": "يدرس سلوك النموذج على بيانات مُعدلة لاكتشاف الأنماط المشبوهة.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["PreAct-Resnet18", "VGG19", "DenseNet-161"]
    },
    {
        "name": "D-ST",
        "description": "يحلل استجابة النموذج للتحولات المكانية لاكتشاف الأنماط الخبيثة.",
        "datasets": ["CIFAR-10", "ImageNet"],
        "models": ["ViT_B_16", "ConvNeXT_tiny", "EfficientNet-B3"]
    },
    {
        "name": "DBD",
        "description": "يطبق كشفاً قائماً على العمق لتحليل هيكل النموذج لاكتشاف التلاعب.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["PreAct-Resnet18", "VGG19_bn", "MobileNetV3-Large"]
    },
    {
        "name": "EP",
        "description": "يقيّم أداء النموذج على مجموعة اختبار مصممة خصيصاً للكشف عن الأبواب الخلفية.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["VGG19", "DenseNet-161", "EfficientNet-B3"]
    },
    {
        "name": "BNP",
        "description": "يستخدم تحليلاً إحصائياً متقدماً للكشف عن الأنماط غير الطبيعية في النموذج.",
        "datasets": ["CIFAR-10", "Tiny ImageNet"],
        "models": ["PreAct-Resnet18", "ConvNeXT_tiny", "ViT_B_16"]
    },
    {
        "name": "FP",
        "description": "يطبق تصفية على معاملات النموذج لإزالة التأثيرات الخبيثة.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["VGG19_bn", "MobileNetV3-Large", "EfficientNet-B3"]
    },
    {
        "name": "FT",
        "description": "يستخدم ضبطاً دقيقاً انتقائياً لإزالة تأثير الباب الخلفي مع الحفاظ على الأداء.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["PreAct-Resnet18", "VGG19", "DenseNet-161"]
    },
    {
        "name": "FT-SAM",
        "description": "يجمع بين الضبط الدقيق وتقنيات التحسين المتقدمة لإزالة الأبواب الخلفية.",
        "datasets": ["CIFAR-10", "ImageNet"],
        "models": ["ViT_B_16", "ConvNeXT_tiny", "EfficientNet-B3"]
    },
    {
        "name": "I-BAU",
        "description": "يطبق خوارزميات تحديث متقدمة لعكس تأثير الهجمات الخبيثة.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["PreAct-Resnet18", "VGG19_bn", "MobileNetV3-Large"]
    },
    {
        "name": "MCR",
        "description": "يحسب معدل تصنيف النموذج على بيانات مُعدلة لاكتشاف السلوك المشبوه.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["VGG19", "DenseNet-161", "EfficientNet-B3"]
    },
    {
        "name": "NAB",
        "description": "يحلل نشاط الخلايا العصبية لاكتشاف الأنماط غير الطبيعية المرتبطة بالأبواب الخلفية.",
        "datasets": ["CIFAR-10", "Tiny ImageNet"],
        "models": ["PreAct-Resnet18", "ConvNeXT_tiny", "ViT_B_16"]
    },
    {
        "name": "NAD",
        "description": "يكتشف الانحرافات في تنشيط الخلايا العصبية التي قد تشير إلى وجود أبواب خلفية.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["VGG19_bn", "MobileNetV3-Large", "EfficientNet-B3"]
    },
    {
        "name": "NC",
        "description": "يفحص اكتمال الشبكة العصبية لاكتشاف التغييرات غير المصرح بها.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["PreAct-Resnet18", "VGG19", "DenseNet-161"]
    },
    {
        "name": "NPD",
        "description": "يطبق كشفاً استباقياً على الشبكة العصبية لمنع هجمات الباب الخلفي.",
        "datasets": ["CIFAR-10", "ImageNet"],
        "models": ["ViT_B_16", "ConvNeXT_tiny", "EfficientNet-B3"]
    },
    {
        "name": "RNP",
        "description": "يعيد هيكلة معاملات الشبكة العصبية لإزالة التأثيرات الخبيثة.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["PreAct-Resnet18", "VGG19_bn", "MobileNetV3-Large"]
    },
    {
        "name": "SAU",
        "description": "يستخدم التحديث الانتقائي للوزن للحفاظ على الأداء مع إزالة الأبواب الخلفية.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["VGG19", "DenseNet-161", "EfficientNet-B3"]
    },
    {
        "name": "SS",
        "description": "يطبق تحليلاً طيفياً على النموذج لاكتشاف الأنماط الخبيثة.",
        "datasets": ["CIFAR-10", "Tiny ImageNet"],
        "models": ["PreAct-Resnet18", "ConvNeXT_tiny", "ViT_B_16"]
    },
    {
        "name": "STRIP",
        "description": "يكشف الأبواب الخلفية من خلال تحليل استجابة النموذج للعينات المُعدلة.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["VGG19_bn", "MobileNetV3-Large", "EfficientNet-B3"]
    },
    {
        "name": "BEATRIX",
        "description": "نظام متقدم لتحليل سلوك النموذج لاكتشاف الانحرافات المرتبطة بالأبواب الخلفية.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["PreAct-Resnet18", "VGG19", "DenseNet-161"]
    },
    {
        "name": "SCAN",
        "description": "يفحص بنية النموذج باستخدام تحليل شبكي متقدم للكشف عن التلاعب.",
        "datasets": ["CIFAR-10", "ImageNet"],
        "models": ["ViT_B_16", "ConvNeXT_tiny", "EfficientNet-B3"]
    },
    {
        "name": "SPECTRE",
        "description": "يستخدم تقنيات تحليل طيفي متقدمة لاكتشاف الأنماط الخبيثة في النموذج.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["PreAct-Resnet18", "VGG19_bn", "MobileNetV3-Large"]
    },
    {
        "name": "AGPD",
        "description": "يطبق كشفاً متقدماً يعتمد على التدرج للكشف عن الأبواب الخلفية.",
        "datasets": ["CIFAR-10", "GTSRB"],
        "models": ["VGG19", "DenseNet-161", "EfficientNet-B3"]
    },
    {
        "name": "SentiNet",
        "description": "يستخدم تحليلاً بصرياً لاكتشاف المناطق الحساسة في الصور التي قد تحتوي على محفزات هجوم.",
        "datasets": ["CIFAR-10", "Tiny ImageNet"],
        "models": ["PreAct-Resnet18", "ConvNeXT_tiny", "ViT_B_16"]
    },
    {
        "name": "TeCo",
        "description": "يطبق فحوصات تناسق على النموذج خلال التدريب لاكتشاف السلوك المشبوه.",
        "datasets": ["CIFAR-10", "CIFAR-100"],
        "models": ["VGG19_bn", "MobileNetV3-Large", "EfficientNet-B3"]
    }
]

# بيانات نتائج الأداء
performance_data = {
    "أسلوب الدفاع": ["بدون دفاع", "STRIP", "Neural Cleanse", "Fine-Pruning", "ABL", "NAD"],
    "BadNets (ASR)": [99.8, 10.3, 2.1, 1.5, 1.8, 2.5],
    "Blend (ASR)": [98.5, 15.2, 5.7, 3.2, 4.1, 3.8],
    "WaNet (ASR)": [96.2, 88.5, 60.1, 55.4, 12.3, 15.7],
    "متوسط الدقة النظيفة (CDA)": [94.1, 93.8, 92.5, 91.0, 93.2, 94.0],
    "F1-Score": [0.92, 0.93, 0.91, 0.90, 0.93, 0.94],
    "Recall": [0.91, 0.92, 0.90, 0.89, 0.92, 0.93],
    "Accuracy": [0.94, 0.94, 0.93, 0.91, 0.93, 0.94]
}


# إنشاء واجهة المستخدم
def main():
    st.markdown('<h1 class="main-header">أساليب الهجوم والدفاع ضد الباب الخلفي في الذكاء الاصطناعي</h1>',
                unsafe_allow_html=True)

    # إنشاء علامات تبويب
    tab1, tab2, tab3, tab4 = st.tabs(["نظرة عامة", "أساليب الهجوم", "أساليب الدفاع", "نتائج الأداء"])

    with tab1:
        st.markdown('<h2 class="sub-header">نظرة عامة</h2>', unsafe_allow_html=True)
        st.write("""
        هذا الكتالوج يعرض 16 أسلوب هجوم و 28 أسلوب دفاع/كشف ضد الباب الخلفي في نماذج التعلم العميق. 
        الباب الخلفي (Backdoor) في نماذج الذكاء الاصطناعي هو هجوم خبيث يتم فيه تعديل النموذج ليتصرف بشكل طبيعي على المدخلات العادية، 
        ولكن ينفذ سلوكاً ضاراً عند وجود محفز معين في المدخلات.
        """)

        # إحصائيات عامة
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("عدد أساليب الهجوم", len(attack_methods))
        with col2:
            st.metric("عدد أساليب الدفاع", len(defense_methods))
        with col3:
            st.metric("مجموعات البيانات", "4")
        with col4:
            st.metric("النماذج المستخدمة", "8")

        # رسم بياني لتوزيع الأساليب
        fig = go.Figure(data=[
            go.Bar(name='أساليب الهجوم', x=['الهجمات'], y=[len(attack_methods)], marker_color='#b21f1f'),
            go.Bar(name='أساليب الدفاع', x=['الدفاعات'], y=[len(defense_methods)], marker_color='#1a2a6c')
        ])
        fig.update_layout(title='توزيع أساليب الهجوم والدفاع')
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown('<h2 class="sub-header">أساليب الهجوم (16 أسلوب)</h2>', unsafe_allow_html=True)

        # خيارات التصفية
        col1, col2 = st.columns(2)
        with col1:
            selected_dataset = st.selectbox("تصفية حسب مجموعة البيانات", ["الكل"] + list(
                set([d for method in attack_methods for d in method['datasets']])))
        with col2:
            selected_model = st.selectbox("تصفية حسب النموذج", ["الكل"] + list(
                set([m for method in attack_methods for m in method['models']])))

        # عرض أساليب الهجوم
        for i, method in enumerate(attack_methods):
            if selected_dataset != "الكل" and selected_dataset not in method['datasets']:
                continue
            if selected_model != "الكل" and selected_model not in method['models']:
                continue

            with st.container():
                st.markdown(f'<div class="metric-card attack-card">', unsafe_allow_html=True)
                st.markdown(f"### {method['name']}")
                st.write(method['description'])

                # عرض النماذج المستخدمة
                st.write("**النماذج المستخدمة:**")
                model_cols = st.columns(4)
                for j, model in enumerate(method['models']):
                    with model_cols[j % 4]:
                        st.markdown(f'<span class="model-badge">{model}</span>', unsafe_allow_html=True)

                # عرض مجموعات البيانات
                st.write("**مجموعات البيانات:**")
                data_cols = st.columns(4)
                for j, dataset in enumerate(method['datasets']):
                    with data_cols[j % 4]:
                        st.markdown(f'<span class="dataset-badge">{dataset}</span>', unsafe_allow_html=True)

                st.markdown('</div>', unsafe_allow_html=True)

    with tab3:
        st.markdown('<h2 class="sub-header">أساليب الدفاع (28 أسلوب)</h2>', unsafe_allow_html=True)

        # خيارات التصفية
        col1, col2 = st.columns(2)
        with col1:
            selected_dataset = st.selectbox("تصفية حسب مجموعة البيانات ", ["الكل"] + list(
                set([d for method in defense_methods for d in method['datasets']])))
        with col2:
            selected_model = st.selectbox("تصفية حسب النموذج ", ["الكل"] + list(
                set([m for method in defense_methods for m in method['models']])))

        # عرض أساليب الدفاع
        for i, method in enumerate(defense_methods):
            if selected_dataset != "الكل" and selected_dataset not in method['datasets']:
                continue
            if selected_model != "الكل" and selected_model not in method['models']:
                continue

            with st.container():
                st.markdown(f'<div class="metric-card defense-card">', unsafe_allow_html=True)
                st.markdown(f"### {method['name']}")
                st.write(method['description'])

                # عرض النماذج المستخدمة
                st.write("**النماذج المستخدمة:**")
                model_cols = st.columns(4)
                for j, model in enumerate(method['models']):
                    with model_cols[j % 4]:
                        st.markdown(f'<span class="model-badge">{model}</span>', unsafe_allow_html=True)

                # عرض مجموعات البيانات
                st.write("**مجموعات البيانات:**")
                data_cols = st.columns(4)
                for j, dataset in enumerate(method['datasets']):
                    with data_cols[j % 4]:
                        st.markdown(f'<span class="dataset-badge">{dataset}</span>', unsafe_allow_html=True)

                st.markdown('</div>', unsafe_allow_html=True)

    with tab4:
        st.markdown('<h2 class="sub-header">نتائج أداء أساليب الدفاع ضد الهجمات</h2>', unsafe_allow_html=True)

        # تحويل بيانات الأداء إلى DataFrame
        df = pd.DataFrame(performance_data)

        # عرض الجدول
        st.dataframe(df, use_container_width=True)

        # رسم بياني للأداء
        st.markdown("### مقارنة أداء أساليب الدفاع")

        fig = make_subplots(rows=2, cols=2,
                            subplot_titles=("معدل نجاح الهجوم (ASR)", "الدقة على البيانات النظيفة (CDA)", "F1-Score",
                                            "Recall"))

        # ASR
        fig.add_trace(go.Bar(name='BadNets', x=df['أسلوب الدفاع'], y=df['BadNets (ASR)'], marker_color='#b21f1f'),
                      row=1, col=1)
        fig.add_trace(go.Bar(name='Blend', x=df['أسلوب الدفاع'], y=df['Blend (ASR)'], marker_color='#fdbb2d'), row=1,
                      col=1)
        fig.add_trace(go.Bar(name='WaNet', x=df['أسلوب الدفاع'], y=df['WaNet (ASR)'], marker_color='#1a2a6c'), row=1,
                      col=1)

        # CDA
        fig.add_trace(
            go.Bar(name='CDA', x=df['أسلوب الدفاع'], y=df['متوسط الدقة النظيفة (CDA)'], marker_color='#4caf50'), row=1,
            col=2)

        # F1-Score
        fig.add_trace(go.Bar(name='F1-Score', x=df['أسلوب الدفاع'], y=df['F1-Score'], marker_color='#2196f3'), row=2,
                      col=1)

        # Recall
        fig.add_trace(go.Bar(name='Recall', x=df['أسلوب الدفاع'], y=df['Recall'], marker_color='#9c27b0'), row=2, col=2)

        fig.update_layout(height=600, showlegend=True, title_text="مقارنة أداء أساليب الدفاع")
        st.plotly_chart(fig, use_container_width=True)

        # شرح المقاييس
        with st.expander("شرح المقاييس المستخدمة"):
            st.markdown("""
            - **ASR (معدل نجاح الهجوم)**: نسبة النجاح في تنشيط الباب الخلفي (كلما قل كان أفضل)
            - **CDA (الدقة على البيانات النظيفة)**: دقة النموذج على البيانات غير المسمومة (كلما ارتفع كان أفضل)
            - **F1-Score**: مقياس يجمع بين الدقة والاستدعاء (كلما ارتفع كان أفضل)
            - **Recall**: نسبة العينات الإيجابية التي تم التعرف عليها correctly (كلما ارتفع كان أفضل)
            - **Accuracy**: الدقة العامة للنموذج في التصنيف (كلما ارتفع كان أفضل)
            """)


if __name__ == "__main__":
    main()