import math
import torch
import torch.nn as nn


class ECAAttention(nn.Module):
    """Efficient Channel Attention (1D Conv over channels)."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(max(channels, 2)) + b) / gamma))
        k = max(3, t if t % 2 == 1 else t + 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, 1, C)
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv1d(y).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)


class SeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        stride: int = 1,
    ):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.pointwise(self.depthwise(x))))


class HybridLiExMiniXceptionBlock(nn.Module):
    """Residual hat + SeparableConv2d + ECA + downsample."""

    def __init__(self, in_channels: int, out_channels: int, pool_stride: int = 2):
        super().__init__()
        self.sep_conv1 = SeparableConv2d(in_channels, out_channels)
        self.sep_conv2 = SeparableConv2d(out_channels, out_channels)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.sep_conv1(x)
        out = self.sep_conv2(out)
        out = self.eca(out)
        out = self.pool(out)
        return self.out_relu(out + residual)


class HybridLiExMiniXceptionNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 7,
        channels: list[int] | None = None,
        dropout: float = 0.4,
    ):
        super().__init__()
        if channels is None:
            channels = [24, 48, 96, 128]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], kernel_size=3, stride=1, padding=1, bias=False),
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.gap(x)
        x = torch.flatten(x, 1)
        return self.head(x)