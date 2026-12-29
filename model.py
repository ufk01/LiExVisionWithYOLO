import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ECAAttention(nn.Module):
    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(max(channels, 2)) + b) / gamma))
        k = max(3, t if t % 2 == 1 else t + 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x).flatten(1).unsqueeze(1)
        y = self.conv1d(y).transpose(1, 2).unsqueeze(-1)
        return x * self.sigmoid(y)


class SpatialGate(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        scale = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * scale


class SeparableConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, act: bool = True):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False
        )
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=False) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pointwise(self.depthwise(x))))


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class HybridBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        pool_stride: int = 2,
        use_spatial: bool = True,
        use_eca: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.conv1 = SeparableConv2d(in_ch, out_ch, stride=1, act=True)
        self.conv2 = SeparableConv2d(out_ch, out_ch, stride=1, act=False)
        self.eca = ECAAttention(out_ch) if use_eca else nn.Identity()
        self.spatial = SpatialGate(kernel_size=7) if use_spatial else nn.Identity()

        self.pool_stride = pool_stride
        self.pool = (
            nn.MaxPool2d(kernel_size=3, stride=pool_stride, padding=1)
            if pool_stride > 1
            else nn.Identity()
        )

        shortcut_layers: list[nn.Module] = []
        if pool_stride > 1:
            shortcut_layers.append(nn.AvgPool2d(kernel_size=3, stride=pool_stride, padding=1))
        if in_ch != out_ch:
            shortcut_layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ])
        self.shortcut = nn.Sequential(*shortcut_layers) if shortcut_layers else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.out_act = nn.SiLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.eca(out)
        out = self.spatial(out)
        out = self.pool(out)
        return self.out_act(self.drop_path(out) + res)


class HybridLiExMiniXceptionNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 4,
        channels: list[int] | None = None,
        pool_strides: list[int] | None = None,
        dropout: float = 0.35,
        use_dual_pool: bool = True,
        use_spatial: bool = True,
        use_eca: bool = True,
        drop_path: float = 0.0,
    ):
        super().__init__()
        if channels is None:
            channels = [24, 48, 96, 128]
        if pool_strides is None:
            pool_strides = [2, 2, 1]
        if len(pool_strides) != len(channels) - 1:
            raise ValueError("pool_strides uzunlugu len(channels) - 1 olmali.")

        num_blocks = len(channels) - 1
        drop_rates = (
            [drop_path * (i / max(1, num_blocks - 1)) for i in range(num_blocks)]
            if num_blocks > 1
            else [drop_path]
        )

        self.use_dual_pool = use_dual_pool
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.SiLU(inplace=False),
        )
        self.stages = nn.Sequential(
            *[
                HybridBlock(
                    channels[i],
                    channels[i + 1],
                    pool_stride=pool_strides[i],
                    use_spatial=use_spatial,
                    use_eca=use_eca,
                    drop_path=drop_rates[i],
                )
                for i in range(num_blocks)
            ]
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        head_in = channels[-1] * 2 if use_dual_pool else channels[-1]
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(dropout),
            nn.Linear(head_in, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        avg_feat = self.avg_pool(x).flatten(1)
        if self.use_dual_pool:
            max_feat = self.max_pool(x).flatten(1)
            feat = torch.cat([avg_feat, max_feat], dim=1)
        else:
            feat = avg_feat
        return self.head(feat)


def build_scheduler(optimizer: torch.optim.Optimizer, epochs: int = 60, warmup_epochs: int = 3):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return max(1e-2, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def predict_with_tta(model: nn.Module, x: torch.Tensor, use_flip_tta: bool = True) -> torch.Tensor:
    was_training = model.training
    model.eval()
    try:
        probs = F.softmax(model(x).float(), dim=-1)
        if use_flip_tta:
            probs_flip = F.softmax(model(torch.flip(x, dims=[-1])).float(), dim=-1)
            probs = 0.5 * (probs + probs_flip)
        return probs
    finally:
        model.train(was_training)