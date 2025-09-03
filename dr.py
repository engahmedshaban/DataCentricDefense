import os
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

# إنشاء مجلد للصور المخصصة
os.makedirs('./custom_images', exist_ok=True)
os.makedirs('./custom_images/clean', exist_ok=True)
os.makedirs('./custom_images/poisoned', exist_ok=True)