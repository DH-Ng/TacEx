"""Keypoint regression from tactile contact depth maps or masks."""

import torch
import torch.nn as nn

from .feature_extractor_tactile_rgb_images import TactileRGBFeatureExtractor


class TactileDepthFeatureExtractorNetwork(nn.Module):
    """CNN which regresses keypoint positions from one contact map per sensor.

    The pixel coordinates are added as input channels, so that contact positions survive the global pooling.
    """

    def __init__(self, num_keypoints=3, coordinate_dim=3, num_images=2):
        super().__init__()
        layers, inputs = [], num_images + 2
        for channels, groups in ((16, 4), (32, 8), (64, 8), (128, 16)):
            layers += [nn.Conv2d(inputs, channels, 3, stride=2, padding=1), nn.ReLU(), nn.GroupNorm(groups, channels)]
            inputs = channels
        self.cnn = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((1, 1)))
        self.linear = nn.Linear(inputs, num_keypoints * coordinate_dim)

    def forward(self, x):
        # x: (N, H, W, num_images)
        x = x.permute(0, 3, 1, 2)
        n, _, h, w = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device), indexing="ij"
        )
        coords = torch.stack([xx, yy]).expand(n, -1, -1, -1)
        return self.linear(self.cnn(torch.cat([x, coords], dim=1)).flatten(1))


class TactileDepthFeatureExtractor(TactileRGBFeatureExtractor):
    """Trains and applies :class:`TactileDepthFeatureExtractorNetwork`; maps (N, H, W, 1) are in [0, 1]."""

    network_class = TactileDepthFeatureExtractorNetwork

    def _scale_images(self, images: torch.Tensor) -> torch.Tensor:
        # clone: autograd cannot use tensors created in inference mode
        return images.clone()
