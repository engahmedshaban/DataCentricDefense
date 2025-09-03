import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, mobilenet_v3_large, mobilenet_v3_small

class MobileNetV2:
    """MobileNetV2 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return mobilenet_v2(pretrained=pretrained, num_classes=num_classes)

class MobileNetV3Large:
    """MobileNetV3 Large wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return mobilenet_v3_large(pretrained=pretrained, num_classes=num_classes)

class MobileNetV3Small:
    """MobileNetV3 Small wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return mobilenet_v3_small(pretrained=pretrained, num_classes=num_classes)