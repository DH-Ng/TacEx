"""Mapping of deformation quantities onto colors.

This module only depends on numpy, torch and PIL, so it can be used/tested without Isaac Sim.
"""

from __future__ import annotations

import hashlib
import numpy as np
import os
import tempfile
import torch
from pathlib import Path
from PIL import Image

COLORMAPS: dict[str, tuple[tuple[float, float, float], ...]] = {
    # equally spaced RGB stops, interpolated linearly (viridis and turbo: samples of the matplotlib colormaps)
    "viridis": (
        (0.267, 0.005, 0.329),
        (0.282, 0.095, 0.417),
        (0.279, 0.175, 0.483),
        (0.259, 0.252, 0.525),
        (0.230, 0.322, 0.546),
        (0.199, 0.388, 0.555),
        (0.173, 0.449, 0.558),
        (0.149, 0.508, 0.557),
        (0.128, 0.567, 0.551),
        (0.121, 0.626, 0.533),
        (0.158, 0.684, 0.502),
        (0.246, 0.739, 0.452),
        (0.369, 0.789, 0.383),
        (0.516, 0.831, 0.294),
        (0.678, 0.864, 0.190),
        (0.846, 0.887, 0.100),
        (0.993, 0.906, 0.144),
    ),
    "turbo": (
        (0.190, 0.072, 0.232),
        (0.251, 0.252, 0.634),
        (0.276, 0.421, 0.891),
        (0.259, 0.580, 0.999),
        (0.158, 0.736, 0.923),
        (0.093, 0.866, 0.762),
        (0.197, 0.949, 0.595),
        (0.428, 0.994, 0.386),
        (0.644, 0.990, 0.234),
        (0.805, 0.925, 0.205),
        (0.933, 0.812, 0.227),
        (0.993, 0.674, 0.203),
        (0.984, 0.493, 0.128),
        (0.921, 0.315, 0.055),
        (0.816, 0.185, 0.018),
        (0.664, 0.084, 0.004),
        (0.480, 0.016, 0.011),
    ),
    "blue_green_red": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
}
"""Color maps of the deformation visualization. ``viridis`` is perceptually uniform and readable with color vision
deficiencies, ``turbo`` has more contrast."""

DEFAULT_COLORMAP = "viridis"
OVER_RANGE_COLOR = (1.0, 0.0, 1.0)
"""Default color of values above the range (magenta, not part of any color map)."""


def colormap_colors(values: np.ndarray, colormap: str = DEFAULT_COLORMAP, over_color=None) -> np.ndarray:
    """RGB colors (N, 3) in [0, 1] of normalized values.

    Args:
        values: Normalized values, shape (N,). Values outside of [0, 1] get the color of the closest end.
        colormap: Name of a color map in :data:`COLORMAPS`.
        over_color: If given, color of the values above 1.
    """
    if colormap not in COLORMAPS:
        raise ValueError(f"Unknown colormap '{colormap}'. Options: {', '.join(COLORMAPS)}.")
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    stops = np.array(COLORMAPS[colormap])
    positions = np.linspace(0.0, 1.0, len(stops))
    colors = np.stack([np.interp(values, positions, stops[:, i]) for i in range(3)], axis=1)
    if over_color is not None:
        colors[values > 1.0 + 1e-6] = over_color
    return colors


def create_ramp_image(ramp_path=None, width=256, height=4, colormap: str = DEFAULT_COLORMAP) -> str:
    """Writes a horizontal gradient image of a color map.

    Args:
        ramp_path: Output file path. If None, a file in :func:`ramp_cache_dir` is used, which is only written if it
            doesn't exist yet (rewriting an image while the renderer loads it can crash the app).
        width: Image width.
        height: Image height.
        colormap: Name of a color map in :data:`COLORMAPS`.

    Returns:
        Full path to the created PNG image.
    """
    row = np.round(colormap_colors(np.linspace(0.0, 1.0, width), colormap) * 255).astype(np.uint8)
    if ramp_path is None:
        # the content is part of the name, so that a changed color map gets a new file
        digest = hashlib.sha1(row.tobytes()).hexdigest()[:8]
        ramp_path = ramp_cache_dir() / f"{colormap}_{width}x{height}_{digest}.png"
        if ramp_path.is_file():
            return str(ramp_path.resolve())
    ramp_path = Path(ramp_path).resolve()
    ramp_path.parent.mkdir(parents=True, exist_ok=True)
    # write to a temporary file first, so that other processes never read a partial image
    with tempfile.NamedTemporaryFile(dir=ramp_path.parent, suffix=".png", delete=False) as file:
        Image.fromarray(np.repeat(row[None], height, axis=0)).save(file, format="PNG")
    os.replace(file.name, ramp_path)
    return str(ramp_path)


def ramp_cache_dir() -> Path:
    """Writable directory for the color ramp images (the package may be installed read-only)."""
    for root in (Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"), Path(tempfile.gettempdir())):
        path = root / "tacex_uipc" / "color_ramps"
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        if os.access(path, os.W_OK):
            return path
    raise OSError("No writable directory for the color ramp images.")


def normalize_deform_values(
    values: torch.Tensor,
    value_range: tuple[float, float] | None = None,
    log_scale: bool = False,
    log_decades: float = 3.0,
    auto_range_floor: float = 0.0,
    clip_max: float = 1.0,
) -> torch.Tensor:
    """Maps non-negative values to [0, 1] for the color ramp of the deformation vis material.

    Args:
        values: Values to normalize.
        value_range: (min, max) mapped to (0, 1). If None, ``(0, max(values.max(), auto_range_floor))`` is used.
        log_scale: Use a logarithmic mapping. The lower bound is then raised to ``max * 10^-log_decades`` if needed.
        log_decades: Number of decades shown with ``log_scale``.
        auto_range_floor: Min. upper bound of the automatic range, so that numerical noise of an undeformed body is
            not stretched over the whole color ramp.
        clip_max: Upper limit of the result. Values above 1 are above the range, which the material can show in a
            separate color.

    Returns:
        Normalized values in [0, ``clip_max``], same shape as ``values``.
    """
    values = values.clamp_min(0.0)
    if value_range is None:
        vmin, vmax = 0.0, max(float(values.max().item()) if values.numel() else 0.0, auto_range_floor)
    else:
        vmin, vmax = float(value_range[0]), float(value_range[1])
    if vmax <= 0.0 or vmax <= vmin:
        return torch.zeros_like(values)

    if log_scale:
        lo = max(vmin, vmax * 10.0 ** (-log_decades))
        out = (torch.log10(values.clamp_min(lo)) - np.log10(lo)) / (np.log10(vmax) - np.log10(lo))
    else:
        out = (values - vmin) / (vmax - vmin)
    return out.clamp(0.0, clip_max)


# TODO pytorch, batched implementation
def kabsch_rigid_transform(A, B):
    """Compute rotation R (3x3) and translation t (3,) such that R @ A + t approximates B.
    A, B: (N,3) corresponding points. Uses Kabsch (centroid removal + SVD).
    Returns R, t
    """
    assert A.shape == B.shape

    # compute centroids
    centroid_A = A.mean(axis=0)
    centroid_B = B.mean(axis=0)

    # center points
    X = A - centroid_A
    Y = B - centroid_B

    # covariance matrix
    H = X.T @ Y
    U, _, VT = np.linalg.svd(H)

    # optimal rotation
    R = VT.T @ U.T
    if np.linalg.det(R) < 0:
        # Reflection case: correct rotation matrix sotat determinant = 1
        VT[-1, :] *= -1
        R = VT.T @ U.T
    t = centroid_B - R @ centroid_A
    return R, t


def compute_residuals_and_magnitudes(rest_points, current_points):
    """Align rest_points -> current_points rigidly

    Returns
    - residuals = Vt - (R @ V0 + t)
    - mags: magnitudes per-vertex
    - rest_points_aligned: the aligned points
    """
    R, t = kabsch_rigid_transform(rest_points, current_points)
    # map current (deformed) back into rest frame for computing local displacement
    # current_in_rest_frame = (R.T @ (current_points - t).T).T
    # residuals = current_in_rest_frame - rest_points

    rest_points_aligned = (R @ rest_points.T).T + t  # shape (n,3)
    residuals = current_points - rest_points_aligned
    mags = np.linalg.norm(residuals, axis=1)
    return residuals, mags, rest_points_aligned
