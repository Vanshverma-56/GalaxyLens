"""Spatial-region and capacity-matched global-only ResNet-18 models."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .labels import NUM_CLASSES


def region_masks(height: int, width: int, *, device=None) -> torch.Tensor:
    """Partition pixel centres into central, inner and outer radial regions.

    Radius is normalized by half the shorter feature-map dimension. The central
    disk has radius <= 1/3, the inner annulus (1/3, 2/3], and the outer region
    contains every remaining cell, including corners of rectangular maps.
    Empty regions are permitted and pool to zero. The geometric image centre is
    a modelling assumption, not a claim about the physical galaxy centre.
    """
    if height < 1 or width < 1:
        raise ValueError("Feature-map dimensions must be positive")
    y = (torch.arange(height, device=device, dtype=torch.float32) + 0.5 - height / 2) / (min(height, width) / 2)
    x = (torch.arange(width, device=device, dtype=torch.float32) + 0.5 - width / 2) / (min(height, width) / 2)
    radius = torch.sqrt(y[:, None].square() + x[None, :].square())
    return torch.stack((radius <= 1 / 3, (radius > 1 / 3) & (radius <= 2 / 3), radius > 2 / 3))


def pool_regions(features: torch.Tensor) -> torch.Tensor:
    masks = region_masks(*features.shape[-2:], device=features.device).to(features.dtype)
    sums = torch.einsum('bchw,rhw->brc', features, masks)
    counts = masks.sum(dim=(1, 2)).clamp_min(1)
    return sums / counts[None, :, None]


class SpatialRegionResNet18(nn.Module):
    """Fuse global and region averages; optionally repeat global features as control."""

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True, global_only=False):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.conv1, self.bn1, self.relu, self.maxpool = backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
        self.global_only = global_only
        self.projections = nn.ModuleList([
            nn.Sequential(nn.Linear(512, 128), nn.ReLU(inplace=True)) for _ in range(4)
        ])
        self.classifier = nn.Sequential(nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x, ablate_regions=()):
        if any(i not in (0, 1, 2) for i in ablate_regions):
            raise ValueError("Region indices must be 0, 1 or 2")
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        global_features = x.mean(dim=(2, 3))
        regions = global_features[:, None, :].expand(-1, 3, -1) if self.global_only else pool_regions(x)
        if ablate_regions:
            keep = regions.new_ones((1, 3, 1))
            keep[:, list(ablate_regions), :] = 0
            regions = regions * keep
        vectors = (global_features, *regions.unbind(dim=1))
        fused = torch.cat([projection(vector) for projection, vector in zip(self.projections, vectors)], dim=1)
        return self.classifier(fused)


def build_spatial_region_model(num_classes=NUM_CLASSES, pretrained=True):
    return SpatialRegionResNet18(num_classes, pretrained, global_only=False)


def build_global_control_model(num_classes=NUM_CLASSES, pretrained=True):
    return SpatialRegionResNet18(num_classes, pretrained, global_only=True)
