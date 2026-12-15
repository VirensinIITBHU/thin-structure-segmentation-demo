"""ResNet34 encoder + U-Net decoder, as trained. Input (B,1,H,W) in [0,1], output logits; H, W divisible by 32."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


def _dec_block(in_c, out_c, k=3, norm="instance", act="leaky"):
    Norm = nn.InstanceNorm2d if norm == "instance" else nn.BatchNorm2d
    Act = (lambda: nn.LeakyReLU(0.01, inplace=True)) if act == "leaky" else (lambda: nn.ReLU(inplace=True))
    p = k // 2
    return nn.Sequential(nn.Conv2d(in_c, out_c, k, padding=p), Norm(out_c), Act(),
                         nn.Conv2d(out_c, out_c, k, padding=p), Norm(out_c), Act())


class ResNet34UNet(nn.Module):
    """The paper's model: ResNet34 encoder + U-Net decoder (InstanceNorm, LeakyReLU).

    conv1_mode:
      "sum"       - 1-channel first conv initialised with the sum of the RGB filters
      "replicate" - keep the 3-channel conv and repeat the grayscale input 3 times
      "random"    - 1-channel first conv, randomly initialised

    out_stride: resolution of the prediction head relative to the input.
      1 (default) - full-resolution decoder output (the paper's model)
      2 / 4       - decoder stops at 1/2 or 1/4 resolution, logits are
                    bilinearly upsampled (as in DeepLabV3+). Controlled test of
                    whether *output* resolution, not input resolution, matters.
    """

    def __init__(self, pretrained=True, conv1_mode="sum", dec_kernel=3, out_stride=1):
        super().__init__()
        assert conv1_mode in ("sum", "replicate", "random")
        assert out_stride in (1, 2, 4)
        self.out_stride = out_stride
        weights = tvm.ResNet34_Weights.DEFAULT if pretrained else None
        r = tvm.resnet34(weights=weights)
        self.conv1_mode = conv1_mode
        if conv1_mode == "replicate":
            self.conv1 = r.conv1
        else:
            self.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
            if conv1_mode == "sum":
                with torch.no_grad():
                    self.conv1.weight.copy_(r.conv1.weight.sum(dim=1, keepdim=True))
        self.bn1, self.relu, self.maxpool = r.bn1, r.relu, r.maxpool
        self.e1, self.e2, self.e3, self.e4 = r.layer1, r.layer2, r.layer3, r.layer4
        k = dec_kernel
        self.up4, self.d4 = nn.ConvTranspose2d(512, 256, 2, 2), _dec_block(512, 256, k)
        self.up3, self.d3 = nn.ConvTranspose2d(256, 128, 2, 2), _dec_block(256, 128, k)
        self.up2, self.d2 = nn.ConvTranspose2d(128, 64, 2, 2), _dec_block(128, 64, k)
        if out_stride <= 2:
            self.up1, self.d1 = nn.ConvTranspose2d(64, 64, 2, 2), _dec_block(128, 64, k)
        if out_stride == 1:
            self.up0, self.d0 = nn.ConvTranspose2d(64, 32, 2, 2), _dec_block(32, 16, k)
        self.out = nn.Conv2d(16 if out_stride == 1 else 64, 1, 1)

    def forward(self, x):
        size = x.shape[-2:]
        if self.conv1_mode == "replicate":
            x = x.repeat(1, 3, 1, 1)
        e0 = self.relu(self.bn1(self.conv1(x)))          # /2
        e1 = self.e1(self.maxpool(e0))                    # /4
        e2 = self.e2(e1)                                  # /8
        e3 = self.e3(e2)                                  # /16
        e4 = self.e4(e3)                                  # /32
        d = self.d4(torch.cat([self.up4(e4), e3], 1))
        d = self.d3(torch.cat([self.up3(d), e2], 1))
        d = self.d2(torch.cat([self.up2(d), e1], 1))     # /4
        if self.out_stride <= 2:
            d = self.d1(torch.cat([self.up1(d), e0], 1))  # /2
        if self.out_stride == 1:
            d = self.d0(self.up0(d))                      # /1
        logits = self.out(d)
        if self.out_stride > 1:
            logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        return logits
