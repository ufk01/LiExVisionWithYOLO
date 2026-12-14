import math
import torch
import torch.nn as nn


class ECAAttention(nn.Module):
    """LiExNet'teki Efficient Channel Attention (1D Conv over channels)."""

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(max(channels, 2)) + b) / gamma))
        k = t if t % 2 == 1 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, H, W) -> (B, C, 1, 1) -> (B, 1, C)
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv1d(y).transpose(-1, -2).unsqueeze(-1)
        weights = self.sigmoid(y)
        return x * weights


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.pointwise(self.depthwise(x))))


class HybridLiExMiniXceptionBlock(nn.Module):
    """Mini-Xception residual hattı + LiExNet tarzı Conv/SepConv ve ECA modülü."""

    def __init__(self, in_channels, out_channels, pool_stride=2):
        super().__init__()
        self.conv_local = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.sep_conv = SeparableConv2d(out_channels, out_channels)
        self.eca = ECAAttention(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=pool_stride, padding=1)

        self.shortcut = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=pool_stride,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )
        self.out_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv_local(x)
        out = self.sep_conv(out)
        out = self.eca(out)
        out = self.pool(out)
        return self.out_relu(out + residual)


class HybridLiExMiniXceptionNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=7, channels=None, dropout=0.4):
        super().__init__()
        if channels is None:
            channels = [32, 64, 128, 256]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
        )

        self.stages = nn.Sequential(
            *[
                HybridLiExMiniXceptionBlock(channels[i], channels[i + 1], pool_stride=2)
                for i in range(len(channels) - 1)
            ]
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(channels[-1], num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.head(x)