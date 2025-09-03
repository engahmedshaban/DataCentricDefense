import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet

class EfficientNetB0:
    """EfficientNet-B0 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        if pretrained:
            return EfficientNet.from_pretrained('efficientnet-b0', num_classes=num_classes)
        else:
            return EfficientNet.from_name('efficientnet-b0', num_classes=num_classes)

class EfficientNetB1:
    """EfficientNet-B1 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        if pretrained:
            return EfficientNet.from_pretrained('efficientnet-b1', num_classes=num_classes)
        else:
            return EfficientNet.from_name('efficientnet-b1', num_classes=num_classes)

class EfficientNetB2:
    """EfficientNet-B2 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        if pretrained:
            return EfficientNet.from_pretrained('efficientnet-b2', num_classes=num_classes)
        else:
            return EfficientNet.from_name('efficientnet-b2', num_classes=num_classes)

class EfficientNetB3:
    """EfficientNet-B3 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        if pretrained:
            return EfficientNet.from_pretrained('efficientnet-b3', num_classes=num_classes)
        else:
            return EfficientNet.from_name('efficientnet-b3', num_classes=num_classes)

class EfficientNetB4:
    """EfficientNet-B4 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        if pretrained:
            return EfficientNet.from_pretrained('efficientnet-b4', num_classes=num_classes)
        else:
            return EfficientNet.from_name('efficientnet-b4', num_classes=num_classes)