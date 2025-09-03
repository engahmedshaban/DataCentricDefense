import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, convnext_small, convnext_base, convnext_large

class ConvNeXTTiny:
    """ConvNeXT Tiny wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return convnext_tiny(pretrained=pretrained, num_classes=num_classes)

class ConvNeXTSmall:
    """ConvNeXT Small wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return convnext_small(pretrained=pretrained, num_classes=num_classes)

class ConvNeXTBase:
    """ConvNeXT Base wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return convnext_base(pretrained=pretrained, num_classes=num_classes)

class ConvNeXTLarge:
    """ConvNeXT Large wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return convnext_large(pretrained=pretrained, num_classes=num_classes)