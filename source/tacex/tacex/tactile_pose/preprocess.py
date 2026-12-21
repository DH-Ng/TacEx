"""Image preprocessing shared by simulation, real sensor and training.

Taxim and ``RealGelSightSensor`` return floats in [0, 1], recorded datasets store uint8 in [0, 255]. Everything goes
through :func:`to_unit_nchw` so that all end up in [0, 1]. The model input is the difference to a no-contact reference
image of the same sensor.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def to_unit_nchw(img: torch.Tensor) -> torch.Tensor:
    """(N, H, W, 3) or (H, W, 3), uint8 [0, 255] or float [0, 1] -> float (N, 3, H, W) in [0, 1]."""
    if img.ndim == 3:
        img = img[None]
    if img.ndim != 4 or img.shape[-1] != 3:
        raise ValueError(f"Expected an image batch of shape (N, H, W, 3), got {tuple(img.shape)}.")
    if img.dtype == torch.uint8:
        img = img.float() / 255.0
    else:
        img = img.float()
        if img.numel() and img.max() > 1.5:
            raise ValueError("Float images have to be in [0, 1]. Pass 8 bit images as uint8.")
    return img.permute(0, 3, 1, 2)


def to_uint8(img: torch.Tensor) -> torch.Tensor:
    """(N, H, W, 3) float [0, 1] or uint8 -> uint8."""
    if img.dtype == torch.uint8:
        return img
    return (img.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)


def resize(img: torch.Tensor, res: tuple[int, int]) -> torch.Tensor:
    """Resizes (N, C, H, W) to ``res`` = (width, height), antialiased."""
    size = (res[1], res[0])
    if tuple(img.shape[-2:]) == size:
        return img
    return F.interpolate(img, size=size, mode="bilinear", align_corners=False, antialias=True)


def preprocess(rgb: torch.Tensor, ref: torch.Tensor, res: tuple[int, int]) -> torch.Tensor:
    """Difference image (N, 3, height, width) of tactile images and their no-contact reference(s) at ``res``.

    ``ref`` may hold one image for the whole batch.
    """
    rgb = resize(to_unit_nchw(rgb), res)
    ref = resize(to_unit_nchw(ref.to(rgb.device)), res)
    return rgb - ref
