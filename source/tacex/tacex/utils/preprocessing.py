"""Preprocessing of tactile RGB images for observations and networks.

All functions take images (N, height, width, 3) with values in [0, 1] and return new tensors.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from collections.abc import Sequence

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def difference_image(images: torch.Tensor, background: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
    """Change relative to the image without contact: ``0.5 + gain * (images - background) / 2``, clamped to [0, 1].

    0.5 means unchanged. With ``gain=1`` no value is clipped.

    Args:
        images: Tactile images.
        background: Images without contact, (height, width, 3) for all envs or (N, height, width, 3). E.g. a clone of
            the sensor's ``tactile_rgb`` output right after a reset, or a photo of the real sensor.
        gain: Amplifies small changes.
    """
    if background.shape[-3:] != images.shape[1:]:
        raise ValueError(f"Background shape {tuple(background.shape)} does not match images {tuple(images.shape)}.")
    return (0.5 + 0.5 * gain * (images - background.to(images))).clamp(0.0, 1.0)


def resize_images(images: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resizes to ``size`` = (width, height), bilinear with antialiasing."""
    width, height = size
    if images.shape[1:3] == (height, width):
        return images.clone()
    out = F.interpolate(
        images.permute(0, 3, 1, 2), size=(height, width), mode="bilinear", align_corners=False, antialias=True
    )
    return out.permute(0, 2, 3, 1)


def normalize_images(
    images: torch.Tensor, mean: Sequence[float] = IMAGENET_MEAN, std: Sequence[float] = IMAGENET_STD
) -> torch.Tensor:
    """Per channel ``(images - mean) / std``, by default with the ImageNet statistics."""
    return (images - images.new_tensor(mean)) / images.new_tensor(std)
