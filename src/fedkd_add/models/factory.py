"""Image-backbone classifiers for time-frequency inputs.

Reproduces the dissertation's model zoo (ResNet-18/50, ViT-B/16, ImageNet
pre-trained) with two explicit design decisions the dissertation left
under-specified:

- Single-channel adaptation: first conv / patch-embedding weights are
  summed over RGB so the ImageNet prior is preserved for 1-channel input.
- Input geometry: features are bilinearly resized to ``input_size``
  (default 224) inside the wrapper, so CNNs and ViT see the same geometry
  as their ImageNet pre-training and results are comparable across
  architectures.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def _adapt_conv_in_channels(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Return a conv like ``conv`` but with ``in_channels``; pretrained kernels
    are summed across the channel dim (preserves activation scale for
    replicated-gray inputs)."""
    new = nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        w = conv.weight.sum(dim=1, keepdim=True)  # [out, 1, k, k]
        new.weight.copy_(w.repeat(1, in_channels, 1, 1) / in_channels)
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


class SpectroClassifier(nn.Module):
    """Wraps a torchvision backbone; resizes [B, 1, F, T] to a square input."""

    def __init__(self, backbone: nn.Module, input_size: int = 224) -> None:
        super().__init__()
        self.backbone = backbone
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(
                x, size=(self.input_size, self.input_size),
                mode="bilinear", align_corners=False,
            )
        return self.backbone(x)


def create_model(
    name: str,
    num_classes: int = 2,
    pretrained: bool = True,
    in_channels: int = 1,
    input_size: int = 224,
) -> SpectroClassifier:
    name = name.lower()
    if name == "resnet18":
        net = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        net.conv1 = _adapt_conv_in_channels(net.conv1, in_channels)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    elif name == "resnet50":
        net = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
        net.conv1 = _adapt_conv_in_channels(net.conv1, in_channels)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    elif name in ("vit_b_16", "vit"):
        net = torchvision.models.vit_b_16(
            weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        )
        net.conv_proj = _adapt_conv_in_channels(net.conv_proj, in_channels)
        head_in = net.heads.head.in_features
        net.heads = nn.Sequential(nn.Linear(head_in, num_classes))
        input_size = 224  # ViT positional embeddings require 224x224
    else:
        raise ValueError(f"unknown model {name!r} (resnet18|resnet50|vit_b_16)")
    return SpectroClassifier(net, input_size=input_size)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
