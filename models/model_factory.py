import torch
import torch.nn as nn
from torchvision.models import vgg11_bn, vgg13_bn, vgg16_bn, vgg19_bn
from torchvision.models import vgg11, vgg13, vgg16, vgg19
from torchvision.models import densenet121, densenet161, densenet169, densenet201
from torchvision.models import mobilenet_v2, mobilenet_v3_large, mobilenet_v3_small
from torchvision.models import convnext_tiny, convnext_small, convnext_base, convnext_large
from torchvision.models import vit_b_16, vit_b_32, vit_l_16, vit_l_32
from efficientnet_pytorch import EfficientNet

from .preact_resnet import PreActResNet18, PreActResNet34, PreActResNet50


class ModelFactory:
    """
    مصنع لإنشاء النماذج المدعومة
    """

    @staticmethod
    def create_model(model_name: str, num_classes: int = 10, pretrained: bool = False) -> nn.Module:
        """
        إنشاء نموذج بناء على الاسم

        Args:
            model_name: اسم النموذج
            num_classes: عدد الفئات
            pretrained: استخدام أوزان مدربة مسبقاً

        Returns:
            النموذج المطلوب
        """
        model_name = model_name.lower().replace('_', '').replace('-', '')

        # PreAct-ResNet models
        if model_name == "preactresnet18":
            return PreActResNet18(num_classes=num_classes)
        elif model_name == "preactresnet34":
            return PreActResNet34(num_classes=num_classes)
        elif model_name == "preactresnet50":
            return PreActResNet50(num_classes=num_classes)

        # VGG models
        elif model_name == "vgg11":
            return vgg11(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "vgg13":
            return vgg13(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "vgg16":
            return vgg16(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "vgg19":
            return vgg19(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "vgg11bn":
            return vgg11_bn(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "vgg13bn":
            return vgg13_bn(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "vgg16bn":
            return vgg16_bn(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "vgg19bn":
            return vgg19_bn(pretrained=pretrained, num_classes=num_classes)

        # DenseNet models
        elif model_name == "densenet121":
            return densenet121(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "densenet161":
            return densenet161(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "densenet169":
            return densenet169(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "densenet201":
            return densenet201(pretrained=pretrained, num_classes=num_classes)

        # MobileNet models
        elif model_name == "mobilenetv2":
            return mobilenet_v2(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "mobilenetv3large":
            return mobilenet_v3_large(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "mobilenetv3small":
            return mobilenet_v3_small(pretrained=pretrained, num_classes=num_classes)

        # EfficientNet models
        elif model_name == "efficientnetb0":
            if pretrained:
                return EfficientNet.from_pretrained('efficientnet-b0', num_classes=num_classes)
            else:
                return EfficientNet.from_name('efficientnet-b0', num_classes=num_classes)
        elif model_name == "efficientnetb1":
            if pretrained:
                return EfficientNet.from_pretrained('efficientnet-b1', num_classes=num_classes)
            else:
                return EfficientNet.from_name('efficientnet-b1', num_classes=num_classes)
        elif model_name == "efficientnetb2":
            if pretrained:
                return EfficientNet.from_pretrained('efficientnet-b2', num_classes=num_classes)
            else:
                return EfficientNet.from_name('efficientnet-b2', num_classes=num_classes)
        elif model_name == "efficientnetb3":
            if pretrained:
                return EfficientNet.from_pretrained('efficientnet-b3', num_classes=num_classes)
            else:
                return EfficientNet.from_name('efficientnet-b3', num_classes=num_classes)
        elif model_name == "efficientnetb4":
            if pretrained:
                return EfficientNet.from_pretrained('efficientnet-b4', num_classes=num_classes)
            else:
                return EfficientNet.from_name('efficientnet-b4', num_classes=num_classes)

        # ConvNeXT models
        elif model_name == "convnexttiny":
            return convnext_tiny(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "convnextsmall":
            return convnext_small(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "convnextbase":
            return convnext_base(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "convnextlarge":
            return convnext_large(pretrained=pretrained, num_classes=num_classes)

        # Vision Transformer models
        elif model_name == "vitb16":
            return vit_b_16(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "vitb32":
            return vit_b_32(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "vitl16":
            return vit_l_16(pretrained=pretrained, num_classes=num_classes)
        elif model_name == "vitl32":
            return vit_l_32(pretrained=pretrained, num_classes=num_classes)

        else:
            raise ValueError(f"Unknown model: {model_name}")

    @staticmethod
    def get_supported_models() -> list:
        """الحصول على قائمة النماذج المدعومة"""
        return [
            "PreActResNet18", "PreActResNet34", "PreActResNet50",
            "VGG11", "VGG13", "VGG16", "VGG19",
            "VGG11BN", "VGG13BN", "VGG16BN", "VGG19BN",
            "DenseNet121", "DenseNet161", "DenseNet169", "DenseNet201",
            "MobileNetV2", "MobileNetV3Large", "MobileNetV3Small",
            "EfficientNetB0", "EfficientNetB1", "EfficientNetB2", "EfficientNetB3", "EfficientNetB4",
            "ConvNeXTTiny", "ConvNeXTSmall", "ConvNeXTBase", "ConvNeXTLarge",
            "ViTB16", "ViTB32", "ViTL16", "ViTL32"
        ]

    @staticmethod
    def get_model_info(model_name: str) -> dict:
        """الحصول على معلومات عن النموذج"""
        model_name = model_name.lower().replace('_', '').replace('-', '')

        info = {
            'parameters': 'N/A',
            'size': 'N/A',
            'year': 'N/A',
            'paper': 'N/A'
        }

        # معلومات النماذج
        if 'preactresnet' in model_name:
            info.update({
                'parameters': '11.7M-25.6M',
                'size': 'Medium',
                'year': '2016',
                'paper': 'Identity Mappings in Deep Residual Networks'
            })
        elif 'vgg' in model_name:
            info.update({
                'parameters': '133M-144M',
                'size': 'Large',
                'year': '2014',
                'paper': 'Very Deep Convolutional Networks for Large-Scale Image Recognition'
            })
        elif 'densenet' in model_name:
            info.update({
                'parameters': '8.0M-20.0M',
                'size': 'Medium',
                'year': '2017',
                'paper': 'Densely Connected Convolutional Networks'
            })
        elif 'mobilenet' in model_name:
            info.update({
                'parameters': '3.5M-5.5M',
                'size': 'Small',
                'year': '2019',
                'paper': 'Searching for MobileNetV3'
            })
        elif 'efficientnet' in model_name:
            info.update({
                'parameters': '5.3M-19M',
                'size': 'Small-Large',
                'year': '2019',
                'paper': 'EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks'
            })
        elif 'convnext' in model_name:
            info.update({
                'parameters': '29M-197M',
                'size': 'Medium-Large',
                'year': '2022',
                'paper': 'A ConvNet for the 2020s'
            })
        elif 'vit' in model_name:
            info.update({
                'parameters': '86M-307M',
                'size': 'Large',
                'year': '2020',
                'paper': 'An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale'
            })

        return info