import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from attacks.badnets import BadNets
from attacks.blended import BlendedAttack


# نموذج شبكة عصبية بسيطة
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# تحميل البيانات
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

train_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=128, shuffle=True)
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=128, shuffle=False)


# اختبار هجوم BadNets
def test_badnets():
    print("Testing BadNets attack...")
    model = SimpleCNN(num_classes=10)
    attack = BadNets(target_class=0, poison_ratio=0.1, trigger_size=4)

    results = attack.train(model, train_loader, test_loader, epochs=10, lr=0.001)
    print("BadNets Results:", results)


# اختبار هجوم Blended
def test_blended():
    print("Testing Blended attack...")
    model = SimpleCNN(num_classes=10)
    attack = BlendedAttack(target_class=0, poison_ratio=0.1, blend_alpha=0.2)

    results = attack.train(model, train_loader, test_loader, epochs=10, lr=0.001)
    print("Blended Results:", results)


if __name__ == "__main__":
    test_badnets()
    test_blended()