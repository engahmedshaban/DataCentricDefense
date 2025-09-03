import torch
import torch.nn as nn
from torchvision.models import vgg11, vgg13, vgg16, vgg19
from torchvision.models import vgg11_bn, vgg13_bn, vgg16_bn, vgg19_bn

class VGG11:
    """VGG11 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vgg11(pretrained=pretrained, num_classes=num_classes)

class VGG13:
    """VGG13 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vgg13(pretrained=pretrained, num_classes=num_classes)

class VGG16:
    """VGG16 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vgg16(pretrained=pretrained, num_classes=num_classes)

class VGG19:
    """VGG19 wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vgg19(pretrained=pretrained, num_classes=num_classes)

class VGG11BN:
    """VGG11 with BatchNorm wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vgg11_bn(pretrained=pretrained, num_classes=num_classes)

class VGG13BN:
    """VGG13 with BatchNorm wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vgg13_bn(pretrained=pretrained, num_classes=num_classes)

class VGG16BN:
    """VGG16 with BatchNorm wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vgg16_bn(pretrained=pretrained, num_classes=num_classes)

class VGG19BN:
    """VGG19 with BatchNorm wrapper class"""
    def __new__(cls, pretrained=False, num_classes=10):
        return vgg19_bn(pretrained=pretrained, num_classes=num_classes)