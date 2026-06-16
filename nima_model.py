"""NIMA model built on MobileNet V1 matching idealo/image-quality-assessment Keras weights.

Keras MobileNet uses asymmetric padding (0,1,0,1) for stride-2 depthwise layers.
We replicate this with F.pad to ensure weight compatibility.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.stride = stride
        # For stride-2: Keras pads (0,1,0,1) then uses 'valid' conv → we pad manually
        self.dw_conv = nn.Conv2d(in_ch, in_ch, 3, stride=stride,
                                 padding=1 if stride == 1 else 0,
                                 groups=in_ch, bias=False)
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.dw_relu = nn.ReLU6(inplace=True)

        self.pw_conv = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        self.pw_relu = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 2:
            # Asymmetric padding matching Keras ZeroPadding2D((0,1),(0,1))
            x = F.pad(x, (0, 1, 0, 1))
        x = self.dw_relu(self.dw_bn(self.dw_conv(x)))
        x = self.pw_relu(self.pw_bn(self.pw_conv(x)))
        return x


class MobileNetV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem_conv = nn.Conv2d(3, 32, 3, stride=2, padding=0, bias=False)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_relu = nn.ReLU6(inplace=True)

        cfg = [
            (32, 64, 1),
            (64, 128, 2),
            (128, 128, 1),
            (128, 256, 2),
            (256, 256, 1),
            (256, 512, 2),
            (512, 512, 1),
            (512, 512, 1),
            (512, 512, 1),
            (512, 512, 1),
            (512, 512, 1),
            (512, 1024, 2),
            (1024, 1024, 1),
        ]
        self.layers = nn.ModuleList([DepthwiseSeparableBlock(*c) for c in cfg])
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Keras initial conv also uses asymmetric padding for stride-2
        x = F.pad(x, (0, 1, 0, 1))
        x = self.stem_relu(self.stem_bn(self.stem_conv(x)))
        for layer in self.layers:
            x = layer(x)
        return self.pool(x).flatten(1)


class NIMA(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = MobileNetV1()
        self.head = nn.Sequential(
            nn.Dropout(p=0.75),
            nn.Linear(1024, 10),
            nn.Softmax(dim=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def mean_score(dist: torch.Tensor) -> torch.Tensor:
    buckets = torch.arange(1, 11, dtype=torch.float32, device=dist.device)
    return (dist * buckets).sum(dim=1)


def std_score(dist: torch.Tensor) -> torch.Tensor:
    buckets = torch.arange(1, 11, dtype=torch.float32, device=dist.device)
    mean = (dist * buckets).sum(dim=1, keepdim=True)
    return (dist * (buckets.unsqueeze(0) - mean) ** 2).sum(dim=1).sqrt()
