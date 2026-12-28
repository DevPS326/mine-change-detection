"""Siamese U-Net: one shared encoder reads both dates, one decoder draws the change map.

Sharing the encoder means the same ground gives the same features on both dates, so
subtracting them leaves mostly what really changed.
"""
import torch
from torch import nn
import torchvision

CHANNELS = {"resnet18": (64, 64, 128, 256, 512), "resnet34": (64, 64, 128, 256, 512)}


def conv(n_in, n_out, k=3):
    return nn.Sequential(nn.Conv2d(n_in, n_out, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(n_out), nn.ReLU(inplace=True))


class Up(nn.Module):
    """Double the resolution, then mix in the finer encoder features (the skip)."""

    def __init__(self, n_in, n_skip, n_out):
        super().__init__()
        self.mix = nn.Sequential(conv(n_in + n_skip, n_out), conv(n_out, n_out))

    def forward(self, x, skip=None):
        x = nn.functional.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.mix(x if skip is None else torch.cat([x, skip], 1))


class SiameseUNet(nn.Module):
    def __init__(self, encoder="resnet34", pretrained=True):
        super().__init__()
        net = getattr(torchvision.models, encoder)(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)            # 1/2 size
        self.stages = nn.ModuleList([nn.Sequential(net.maxpool, net.layer1),   # 1/4
                                     net.layer2, net.layer3, net.layer4])      # 1/8, 1/16, 1/32
        c = CHANNELS[encoder]
        self.fuse = nn.ModuleList([conv(3 * n, n, k=1) for n in c])
        self.up = nn.ModuleList([Up(c[4], c[3], 256), Up(256, c[2], 128),
                                 Up(128, c[1], 64), Up(64, c[0], 32), Up(32, 0, 16)])
        self.head = nn.Conv2d(16, 1, 1)
        nn.init.constant_(self.head.bias, -2.2)   # start by expecting about 10% change, not 50%

    def encode(self, x):
        out = [self.stem(x)]
        for stage in self.stages:
            out.append(stage(out[-1]))
        return out

    def forward(self, before, after):
        """Two [N,3,H,W] inputs, one [N,1,H,W] output. A sigmoid turns it into 0..1."""
        fused = [f(torch.cat([a, b, (a - b).abs()], 1))
                 for f, a, b in zip(self.fuse, self.encode(before), self.encode(after))]
        x = fused[4]
        for up, skip in zip(self.up, [fused[3], fused[2], fused[1], fused[0], None]):
            x = up(x, skip)
        return self.head(x)
