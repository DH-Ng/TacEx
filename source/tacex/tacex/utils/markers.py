"""Batched rendering, features and augmentation of tactile marker motion.

Marker motion has the layout of the sensor's ``marker_motion`` output: (num_envs, 2, num_markers, 2), where dim 1 is
[initial, current] and the last dim is the [x, y] pixel position (x to the right, y down).
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from collections.abc import Sequence

from isaaclab.utils import configclass

"""
Rendering.
"""


def render_markers(
    positions: torch.Tensor,
    image_size: tuple[int, int] = (320, 240),
    radius_px: float = 3.0,
    softness_px: float = 0.55,
    visible: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draws markers as dark, soft edged dots on white images, for all envs at once.

    A batched version of ``FOTSMarkerSimulator.draw_markers``; with the default radius and softness the images are
    close to, but not identical with, its images.

    Args:
        positions: (N, M, 2) marker pixels [x, y]; integer values are pixel centers. Non-finite positions are skipped.
        image_size: (width, height) of the images.
        radius_px: Radius of the dots.
        softness_px: Width of the edge: standard deviation of the blur of the disk.
        visible: (N, M) bool, markers which are False are not drawn.

    Returns:
        Images (N, height, width) in [0, 1]: 1 = background, 0 = marker. Overlapping dots do not add up.
    """
    if radius_px <= 0 or softness_px <= 0:
        raise ValueError("radius_px and softness_px must be positive.")
    num, num_markers = positions.shape[:2]
    width, height = image_size
    device = positions.device
    positions = positions.float()
    valid = torch.isfinite(positions).all(dim=-1)
    if visible is not None:
        valid = valid & visible.to(device)
    positions = torch.where(valid[..., None], positions, torch.zeros_like(positions))

    # a square patch of pixels around every marker
    reach = math.ceil(radius_px + 3.0 * softness_px)
    steps = torch.arange(-reach, reach + 1, device=device)
    offsets = torch.cartesian_prod(steps, steps)  # (P, 2)
    pixels = positions.round().long()[:, :, None, :] + offsets  # (N, M, P, 2)
    distance = torch.linalg.vector_norm(pixels - positions[:, :, None, :], dim=-1)
    coverage = 0.5 * torch.erfc((distance - radius_px) / (math.sqrt(2.0) * softness_px))

    x, y = pixels[..., 0], pixels[..., 1]
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height) & valid[..., None]
    offset = torch.arange(num, device=device).view(num, 1, 1) * (height * width)
    # pixels outside of their image go into an extra last element
    index = torch.where(inside, offset + y * width + x, num * height * width)
    canvas = coverage.new_zeros(num * height * width + 1)
    if num_markers > 0:
        canvas.scatter_reduce_(0, index.flatten(), coverage.flatten(), reduce="amax")
    return 1.0 - canvas[:-1].view(num, height, width)


def overlay_markers(
    images: torch.Tensor,
    positions: torch.Tensor,
    positions_img_res: tuple[int, int] = (320, 240),
    **render_kwargs,
) -> torch.Tensor:
    """Draws markers onto tactile images.

    The markers are rendered at ``positions_img_res``, resized to the image size and multiplied with the images.

    Args:
        images: (N, height, width, 3) in [0, 1]. Not modified.
        positions: (N, M, 2) marker pixels [x, y] in an image of size ``positions_img_res``, e.g.
            ``marker_motion[:, 1]``.
        positions_img_res: (width, height) the positions refer to, e.g. ``tactile_img_res`` of the marker simulator.
        **render_kwargs: Passed to :func:`render_markers`.

    Returns:
        New images (N, height, width, 3) on the device of ``images``.
    """
    markers = render_markers(positions.to(images.device), positions_img_res, **render_kwargs)
    if markers.shape[1:] != images.shape[1:3]:
        markers = F.interpolate(
            markers[:, None], size=images.shape[1:3], mode="bilinear", align_corners=False, antialias=True
        )[:, 0]
    return images * markers[..., None].to(images.dtype)


"""
Features.
"""


def marker_displacements(marker_motion: torch.Tensor) -> torch.Tensor:
    """Displacement (N, M, 2) of every marker in pixels: current - initial position."""
    return marker_motion[:, 1] - marker_motion[:, 0]


def marker_flow_features(marker_motion: torch.Tensor, visible: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Global motion of the markers: the least squares fit of a shift, rotation and zoom to the marker flow.

    The fit is ``current - mean(current) = (1 + dilation) * R(twist) * (initial - mean(initial))``. It is a summary of
    the image motion; it does not give forces, and local contacts are averaged over all markers.

    Args:
        marker_motion: (N, 2, M, 2), see module docstring.
        visible: (N, M) bool, only these markers are used. Without any, all features of the env are 0.

    Returns:
        ``shear`` (N, 2): mean displacement [x, y] in pixels.
        ``twist`` (N,): rotation around the marker center in radians, positive = clockwise in the image.
        ``dilation`` (N,): relative growth of the distances to the marker center, > 0 = markers move apart.
        ``residual`` (N,): root mean square distance in pixels which the fit does not explain.
    """
    initial, current = marker_motion[:, 0], marker_motion[:, 1]
    if visible is None:
        weight = torch.ones_like(initial[..., 0])
    else:
        weight = visible.to(initial)
    count = weight.sum(dim=1).clamp(min=1.0)
    weight = weight[..., None]
    # hidden markers may be non-finite
    initial = torch.where(weight > 0, initial, torch.zeros_like(initial))
    current = torch.where(weight > 0, current, torch.zeros_like(current))
    center_initial = (initial * weight).sum(dim=1) / count[:, None]
    center_current = (current * weight).sum(dim=1) / count[:, None]
    p = (initial - center_initial[:, None]) * weight
    q = (current - center_current[:, None]) * weight

    spread = (p * p).sum(dim=(1, 2))
    # fewer than two distinct markers define no rotation or zoom
    defined = spread > 1e-6
    spread = torch.where(defined, spread, torch.ones_like(spread))
    a = torch.where(defined, (p * q).sum(dim=(1, 2)) / spread, torch.ones_like(spread))
    b = torch.where(defined, (p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]).sum(dim=1) / spread, 0.0 * spread)
    fitted = torch.stack(
        (a[:, None] * p[..., 0] - b[:, None] * p[..., 1], b[:, None] * p[..., 0] + a[:, None] * p[..., 1]), dim=-1
    )
    residual = (((q - fitted) ** 2).sum(dim=(1, 2)) / count).sqrt()
    return {
        "shear": center_current - center_initial,
        "twist": torch.atan2(b, a),
        "dilation": torch.hypot(a, b) - 1.0,
        "residual": residual,
    }


"""
Augmentation.
"""


@configclass
class MarkerAugmentationCfg:
    """Ranges (low, high) of the marker augmentation parameters. None (default) disables an augmentation.

    Each env draws its own values, which are kept until the env is reset. Which markers are dropped or wrong, and the
    jitter, change from call to call.
    """

    offset_x_px: tuple[float, float] | None = None
    """Shift of all markers (initial and current) along x, e.g. a mounting or calibration error."""
    offset_y_px: tuple[float, float] | None = None
    """Shift of all markers (initial and current) along y."""
    jitter_std_px: tuple[float, float] | None = None
    """Standard deviation of Gaussian noise on the current positions (tracking noise)."""
    dropout_prob: tuple[float, float] | None = None
    """Probability per marker and call that it is not detected: its current position is set to the initial one (no
    motion) and it is marked as not visible."""
    outlier_prob: tuple[float, float] | None = None
    """Probability per marker and call of a false detection: its current position is moved by up to
    :attr:`outlier_max_px` along each axis. It stays marked as visible."""
    outlier_max_px: float = 15.0
    """Maximum offset of a false detection along each axis."""


class MarkerAugmentation:
    """Augments marker motion with per-env random parameters.

    .. code-block:: python

        augmentation = MarkerAugmentation(MarkerAugmentationCfg(jitter_std_px=(0.0, 0.5)), num_envs, device)
        augmentation.reset(env_ids)  # in _reset_idx
        marker_motion, visible = augmentation(self.gsmini.data.output["marker_motion"])
    """

    def __init__(self, cfg: MarkerAugmentationCfg, num_envs: int, device: str):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device

        self.parameters: dict[str, torch.Tensor] = {}
        """Current values of the enabled augmentations: name -> (num_envs,) tensor."""
        for name, value in cfg.to_dict().items():
            if name == "outlier_max_px" or value is None:
                continue
            low, high = value
            if low > high:
                raise ValueError(f"Invalid range of '{name}': {value}.")
            if name == "jitter_std_px" and low < 0:
                raise ValueError(f"'{name}' must not be negative, got {value}.")
            if name.endswith("_prob") and (low < 0 or high > 1):
                raise ValueError(f"'{name}' must be within [0, 1], got {value}.")
            self.parameters[name] = torch.empty(num_envs, device=device)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None):
        """Draws new parameters for the given envs (all if None)."""
        index = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        for name, values in self.parameters.items():
            low, high = getattr(self.cfg, name)
            values[index] = low + torch.rand_like(values[index]) * (high - low)

    def __call__(self, marker_motion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Augments the marker motion.

        Args:
            marker_motion: (num_envs, 2, M, 2), see module docstring. Not modified.

        Returns:
            The augmented marker motion (new tensor) and a (num_envs, M) bool mask of the visible markers.
        """
        if marker_motion.ndim != 4 or marker_motion.shape[0] != self.num_envs or marker_motion.shape[1::2] != (2, 2):
            raise ValueError(f"Expected shape ({self.num_envs}, 2, M, 2), got {tuple(marker_motion.shape)}.")
        params = {name: values.to(marker_motion) for name, values in self.parameters.items()}
        out = marker_motion.clone()
        current = out[:, 1]
        visible = torch.ones_like(current[..., 0], dtype=torch.bool)

        if "jitter_std_px" in params:
            current += params["jitter_std_px"][:, None, None] * torch.randn_like(current)
        if "outlier_prob" in params:
            outlier = torch.rand_like(current[..., 0]) < params["outlier_prob"][:, None]
            offset = (2.0 * torch.rand_like(current) - 1.0) * self.cfg.outlier_max_px
            current += offset * outlier[..., None]
        if "dropout_prob" in params:
            visible = torch.rand_like(current[..., 0]) >= params["dropout_prob"][:, None]
            current[:] = torch.where(visible[..., None], current, out[:, 0])
        for axis, name in enumerate(("offset_x_px", "offset_y_px")):
            if name in params:
                out[..., axis] += params[name][:, None, None]
        return out, visible
