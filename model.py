import torch
import torch.nn as nn

class LeNet5(nn.Module):
    """
    LeNet-5 for CIFAR-10
    """
    def __init__(self, num_classes=10):
        super(LeNet5, self).__init__()
        # TODO
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(inplace=True),
            nn.Linear(120, 84),
            nn.ReLU(inplace=True),
            nn.Linear(84, num_classes),
        )
    
    def forward(self, x):
        # TODO
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class ResidualBlock(nn.Module):
    """
    Residual Block for ResNet
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        # TODO
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # TODO
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        shortcut = self.shortcut(x)

        out += shortcut
        out = self.relu(out)
        return out

class SimplifiedResNet(nn.Module):
    """
    Simplified ResNet for CIFAR-10
    """
    def __init__(self, num_classes=10, num_blocks=3):
        super(SimplifiedResNet, self).__init__()
        # TODO

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)

        self.in_channels = 16

        self.layer1 = self._make_layer(out_channels=16,
                                       num_blocks=num_blocks,
                                       first_stride=1)
        self.layer2 = self._make_layer(out_channels=32,
                                       num_blocks=num_blocks,
                                       first_stride=2)
        self.layer3 = self._make_layer(out_channels=64,
                                       num_blocks=num_blocks,
                                       first_stride=2)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, out_channels, num_blocks, first_stride):
        strides = [first_stride] + [1] * (num_blocks - 1)
        blocks = []
        for stride in strides:
            blocks.append(
                ResidualBlock(self.in_channels, out_channels, stride=stride)
            )
            self.in_channels = out_channels
        return nn.Sequential(*blocks)
    
    def forward(self, x):
        # 입력: (N, 3, 32, 32)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.layer1(out)  
        out = self.layer2(out)  
        out = self.layer3(out)  

        out = self.avg_pool(out)
        out = torch.flatten(out, 1) 
        out = self.fc(out)         
        return out
