import torch
import torch.nn as nn
from torchvision.models import vit_b_16, vit_b_32, vit_l_16, vit_l_32

class ViTB16:
    """Vision Transformer Base 16x16 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vit_b_16(pretrained=pretrained, num_classes=num_classes)

class ViTB32:
    """Vision Transformer Base 32x32 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vit_b_32(pretrained=pretrained, num_classes=num_classes)

class ViTL16:
    """Vision Transformer Large 16x16 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vit_l_16(pretrained=pretrained, num_classes=num_classes)

class ViTL32:
    """Vision Transformer Large 32x32 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vit_l_32(pretrained=pretrained, num_classes=num_classes)