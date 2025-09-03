import torch
import torch.nn as nn
from torchvision.models import densenet121, densenet161, densenet169, densenet201

class DenseNet121:
    """DenseNet121 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return densenet121(pretrained=pretrained, num_classes=num_classes)

class DenseNet161:
    """DenseNet161 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return densenet161(pretrained=pretrained, num_classes=num_classes)

class DenseNet169:
    """DenseNet169 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return densenet169(pretrained=pretrained, num_classes=num_classes)

class DenseNet201:
    """DenseNet201 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return densenet201(pretrained=pretrained, num_classes=num_classes)