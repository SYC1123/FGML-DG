import torch
from torch import nn
from torch.nn import functional as F

from .objectives import apply_style, segmentation_probabilities, style_statistics


class ConvD(nn.Module):
    def __init__(self, in_channels, channels, first=False):
        super().__init__()
        self.first = first
        self.conv1 = nn.Conv2d(in_channels, channels, 3, padding=1)
        self.in1 = nn.InstanceNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.in2 = nn.InstanceNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1)
        self.in3 = nn.InstanceNorm2d(channels)

    def forward(self, x):
        if not self.first:
            x = F.max_pool2d(x, 2)
        x = self.in1(self.conv1(x))
        x = F.leaky_relu(self.in2(self.conv2(x)))
        return F.leaky_relu(self.in3(self.conv3(x)))


class ConvU(nn.Module):
    def __init__(self, channels, first=False):
        super().__init__()
        self.first = first
        if not first:
            self.conv1 = nn.Conv2d(2 * channels, channels, 3, padding=1)
            self.in1 = nn.InstanceNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels // 2, 1)
        self.in2 = nn.InstanceNorm2d(channels // 2)
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=1)
        self.in3 = nn.InstanceNorm2d(channels)

    def forward(self, x, skip):
        if not self.first:
            x = F.leaky_relu(self.in1(self.conv1(x)))
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = F.leaky_relu(self.in2(self.conv2(x)))
        x = torch.cat((skip, x), dim=1)
        return F.leaky_relu(self.in3(self.conv3(x)))


class UNet(nn.Module):
    def __init__(self, width=32, num_classes=1):
        super().__init__()
        self.convd1 = ConvD(1, width, first=True)
        self.convd2 = ConvD(width, 2 * width)
        self.convd3 = ConvD(2 * width, 4 * width)
        self.convd4 = ConvD(4 * width, 8 * width)
        self.convd5 = ConvD(8 * width, 16 * width)
        self.convu4 = ConvU(16 * width, first=True)
        self.convu3 = ConvU(8 * width)
        self.convu2 = ConvU(4 * width)
        self.convu1 = ConvU(2 * width)
        self.seg1 = nn.Conv2d(2 * width, 128, 1)
        self.o = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, num_classes, 3, padding=1),
        )

    def decode(self, x1, x2):
        x3 = self.convd3(x2)
        x4 = self.convd4(x3)
        x5 = self.convd5(x4)
        x = self.convu4(x5, x4)
        x = self.convu3(x, x3)
        x = self.convu2(x, x2)
        x = self.convu1(x, x1)
        return segmentation_probabilities(self.o(self.seg1(x)))

    def forward(self, images, old_style=None, current_weights=(1.0,)):
        # 取风格注入前的 convd2 统计量，用于风格库和对齐损失。
        x1 = self.convd1(images)
        x2 = self.convd2(x1)
        statistics = style_statistics(x2)
        probabilities = []
        for weight in current_weights:
            features = x2
            if old_style is not None and weight != 1.0:
                features = apply_style(x2, old_style, weight)
            probabilities.append(self.decode(x1, features))
        return statistics, tuple(probabilities)
