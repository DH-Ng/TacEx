"""Suggests :class:`TactileImageAugmentationCfg` ranges from images of a real sensor."""

from __future__ import annotations

import numpy as np
import torch
from pathlib import Path

import cv2

from .image_augmentation import TactileImageAugmentationCfg


def load_images(folder: str | Path, size: tuple[int, int] | None = None) -> torch.Tensor:
    """Loads all PNG/JPG images of a folder as (M, height, width, 3) RGB in [0, 1], sorted by file name.

    Args:
        folder: Image folder.
        size: Resize to (width, height). Required if the images differ in size.
    """
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not paths:
        raise FileNotFoundError(f"No PNG or JPG images in '{folder}'.")
    images = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Cannot read image '{path}'.")
        if size is not None and image.shape[1::-1] != tuple(size):
            image = cv2.resize(image, tuple(size), interpolation=cv2.INTER_AREA)
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if len({image.shape for image in images}) > 1:
        raise ValueError("The images differ in size: pass `size`.")
    return torch.from_numpy(np.stack(images)).float() / 255.0


def fit_augmentation_ranges(
    real_images: torch.Tensor,
    sim_background: torch.Tensor,
    percentiles: tuple[float, float] = (2.0, 98.0),
) -> TactileImageAugmentationCfg:
    """Augmentation ranges which cover how real no-contact images differ from the simulated one.

    Fitted are:

    - ``channel_gain``: ratio of the mean colors (real / simulated), per image and channel. This includes brightness
      differences, so ``brightness`` is not set.
    - ``contrast``: ratio of the spatial color variation after removing the gain, per image. Not set if the simulated
      background is (almost) uniform.
    - ``noise_std``: pixel noise between the images, relative to their median image. Needs at least 3 images, else not
      set. It is only meaningful if the images are aligned (same sensor pose, markers do not move).

    Everything else (geometry, blur, gamma, saturation) is not estimated and left disabled. The ranges only describe the
    given images: capture them over the conditions to cover, e.g. several sessions, temperatures and sensors.

    Args:
        real_images: (M, height, width, 3) in [0, 1], without contact, e.g. from :func:`load_images`.
        sim_background: (height, width, 3) in [0, 1], the simulated image without contact, e.g. one env of the sensor's
            ``tactile_rgb`` output after a reset.
        percentiles: Lower and upper percentile of the per image values which become the range limits.

    Returns:
        The augmentation cfg, for images generated from ``sim_background``.
    """
    if real_images.ndim != 4 or real_images.shape[1:] != sim_background.shape or sim_background.shape[-1] != 3:
        raise ValueError(
            "Expected real_images (M, H, W, 3) and sim_background (H, W, 3), got"
            f" {tuple(real_images.shape)} and {tuple(sim_background.shape)}."
        )
    if not 0.0 <= percentiles[0] <= percentiles[1] <= 100.0:
        raise ValueError(f"Invalid percentiles: {percentiles}.")
    real = real_images.double().cpu()
    sim = sim_background.double().cpu()

    def limits(values: torch.Tensor) -> tuple[float, float]:
        q = torch.quantile(values.flatten(), values.new_tensor(percentiles) / 100.0)
        return float(q[0]), float(q[1])

    cfg = TactileImageAugmentationCfg()
    sim_mean = sim.mean(dim=(0, 1))
    if (sim_mean <= 1e-3).any():
        raise ValueError("A color channel of the simulated background is black: no gain can be fitted.")
    gain = real.mean(dim=(1, 2)) / sim_mean  # (M, 3)
    cfg.channel_gain = limits(gain)

    noise_var = real.new_zeros(len(real))
    if len(real) >= 3:
        # fit every channel of every image to the median image: removes differences of color and contrast
        median = real.median(dim=0).values
        median = median - median.mean(dim=(0, 1))
        centered = real - real.mean(dim=(1, 2), keepdim=True)
        slope = (centered * median).sum(dim=(1, 2)) / (median**2).sum(dim=(0, 1)).clamp(min=1e-12)
        residual = centered - slope[:, None, None, :] * median
        # median absolute deviation: ignores single pixels which differ for other reasons
        noise = 1.4826 * residual.abs().flatten(1).median(dim=1).values
        cfg.noise_std = limits(noise)
        noise_var = noise**2

    sim_var = ((sim - sim_mean) ** 2).mean(dim=(0, 1))
    if sim_var.mean().sqrt() > 0.01:
        real_var = real.var(dim=(1, 2), correction=0)
        signal_var = (real_var - noise_var[:, None]).clamp(min=0.0)
        contrast = (signal_var.sum(dim=1) / (gain**2 * sim_var).sum(dim=1)).sqrt()
        cfg.contrast = limits(contrast)
    return cfg
