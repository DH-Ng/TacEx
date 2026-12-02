"""Comparison of simulated with real tactile data.

Images are (N, height, width, 3) with values in [0, 1]; pairs must be aligned and show the same contact.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def image_metrics(sim: torch.Tensor, real: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per image error between simulated and real images.

    Returns:
        (N,) tensors: ``mae`` and ``rmse`` (lower is better), ``psnr`` in dB and ``ssim`` (higher is better, 1 =
        identical). SSIM uses an 11x11 Gaussian window (sigma 1.5), averaged over the channels.
    """
    _check_pair(sim, real)
    real = real.to(sim)
    difference = sim - real
    mse = difference.square().mean(dim=(1, 2, 3))
    return {
        "mae": difference.abs().mean(dim=(1, 2, 3)),
        "rmse": mse.sqrt(),
        "psnr": -10.0 * torch.log10(mse),
        "ssim": _ssim(sim.permute(0, 3, 1, 2), real.permute(0, 3, 1, 2)),
    }


def marker_error(
    sim_positions: torch.Tensor, real_positions: torch.Tensor, visible: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """Per env distance between simulated and real marker positions.

    Args:
        sim_positions: (N, M, 2) pixel positions, e.g. ``marker_motion[:, 1]``.
        real_positions: (N, M, 2) in the same image size and the same marker order.
        visible: (N, M) bool, only these markers are compared. Envs without any give NaN.

    Returns:
        (N,) tensors in pixels: ``mean`` and ``max``.
    """
    _check_pair(sim_positions, real_positions)
    distance = torch.linalg.vector_norm(sim_positions - real_positions.to(sim_positions), dim=-1)
    visible = torch.ones_like(distance, dtype=torch.bool) if visible is None else visible.to(distance.device)
    count = visible.sum(dim=1)
    nan = distance.new_tensor(float("nan"))
    mean = torch.where(visible, distance, 0.0).sum(dim=1) / count
    largest = torch.where(visible, distance, 0.0).amax(dim=1)
    return {"mean": mean, "max": torch.where(count > 0, largest, nan)}


def comparison_grid(sim: torch.Tensor, real: torch.Tensor, difference_gain: float = 4.0) -> torch.Tensor:
    """One image with a row per pair: simulated | real | absolute difference times ``difference_gain``.

    Returns:
        (N * height, 3 * width, 3) in [0, 1].
    """
    _check_pair(sim, real)
    real = real.to(sim)
    difference = (difference_gain * (sim - real).abs()).clamp(0.0, 1.0)
    return torch.cat((sim, real, difference), dim=2).flatten(0, 1)


def _check_pair(sim: torch.Tensor, real: torch.Tensor):
    if sim.shape != real.shape:
        raise ValueError(f"Shapes differ: {tuple(sim.shape)} and {tuple(real.shape)}.")


def _ssim(a: torch.Tensor, b: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """SSIM (N,) of images (N, C, H, W) with data range 1, over the windows which lie fully inside the image."""
    n, c, h, w = a.shape
    if min(h, w) < window:
        raise ValueError(f"Images must be at least {window}x{window} pixels for SSIM, got {w}x{h}.")
    x = torch.arange(window, device=a.device, dtype=a.dtype) - window // 2
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()

    def blur(t):
        t = F.conv2d(t, kernel.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
        return F.conv2d(t, kernel.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)

    mean_a, mean_b = blur(a), blur(b)
    var_a = blur(a * a) - mean_a**2
    var_b = blur(b * b) - mean_b**2
    covariance = blur(a * b) - mean_a * mean_b
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mean_a * mean_b + c1) * (2 * covariance + c2)) / ((mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2))
    return score.mean(dim=(1, 2, 3))
