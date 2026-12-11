"""Batched augmentation of tactile images, e.g. for domain randomization.

This randomizes the sensor camera: how it is mounted and what its images look like.
The markers of the gel and the errors of a marker tracker are randomized by :class:`~tacex.utils.markers.MarkerAugmentation`.

What changes which output of the GelSight sensor:

* ``tactile_rgb`` (image): everything in this module, set with ``GelSightSensorCfg.tactile_image_augmentation``.
* ``marker_motion_image`` (image of the marker dots): the same augmentation as ``tactile_rgb``. In addition, the dots
  are drawn at positions with the offset, rotation and position noise of
  :class:`~tacex.utils.markers.MarkerAugmentationCfg`.
* ``marker_motion`` (marker positions, not an image): :class:`~tacex.utils.markers.MarkerAugmentation`. From this
  module, only shift, rotation and scale apply (:meth:`TactileImageAugmentation.transform_points`).
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from collections.abc import Sequence

from isaaclab.utils import configclass


@configclass
class TactileImageAugmentationCfg:
    """Ranges (low, high) of the augmentation parameters. None (default) disables an augmentation.

    Each env draws its own values, which are kept until the env is reset (see
    :meth:`TactileImageAugmentation.reset`). Only the noise changes from call to call.

    All of them change images. Shift, rotation and scale are geometric and therefore also move marker positions.
    Colors refer to images with values in [0, 1].
    """

    brightness: tuple[float, float] | None = None
    """Offset added to all pixels, e.g. (-0.05, 0.05)."""
    contrast: tuple[float, float] | None = None
    """Scale of the difference to the image's mean color, e.g. (0.8, 1.2)."""
    saturation: tuple[float, float] | None = None
    """Scale of the difference to the gray image, e.g. (0.8, 1.2). 0 gives a gray image."""
    channel_gain: tuple[float, float] | None = None
    """Factor per color channel, drawn independently for R, G and B (color cast), e.g. (0.9, 1.1)."""
    gamma: tuple[float, float] | None = None
    """Exponent applied to the pixel values, e.g. (0.8, 1.25). Must be positive."""
    shift_x_px: tuple[float, float] | None = None
    """Shift of the image content in pixels, positive = to the right."""
    shift_y_px: tuple[float, float] | None = None
    """Shift of the image content in pixels, positive = down."""
    rotation_deg: tuple[float, float] | None = None
    """Rotation of the image content around the image center, positive = clockwise."""
    scale: tuple[float, float] | None = None
    """Zoom around the image center, > 1 enlarges the content. Must be positive."""
    blur_sigma_px: tuple[float, float] | None = None
    """Standard deviation of a Gaussian blur in pixels."""
    noise_std: tuple[float, float] | None = None
    """Standard deviation of Gaussian pixel noise. The std is drawn per env, the noise per pixel and call."""


class TactileImageAugmentation:
    """Augments batches of RGB images (tactile RGB or marker images) with per-env random parameters.

    :meth:`__call__` is for images, :meth:`transform_points` for marker positions.

    The input is not modified, so the sensor's output buffer can be passed directly:

    .. code-block:: python

        augmentation = TactileImageAugmentation(
            TactileImageAugmentationCfg(brightness=(-0.05, 0.05), noise_std=(0.0, 0.02)),
            num_envs=self.num_envs,
            device=self.device,
        )
        # in _reset_idx
        augmentation.reset(env_ids)
        # in _get_observations
        obs = augmentation(self.gsmini.data.output["tactile_rgb"])

    :meth:`__call__` only changes the image passed in. After a geometric augmentation (shift, rotation, scale), use
    :meth:`transform_points` to move marker positions along with it (the sensor does this itself). Contact maps are
    not moved. Pixels from outside the image repeat the border.

    Random numbers come from torch's global generator, i.e. they are reproducible with ``torch.manual_seed``.
    """

    def __init__(self, cfg: TactileImageAugmentationCfg, num_envs: int, device: str):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device

        self.parameters: dict[str, torch.Tensor] = {}
        """Current values of the enabled augmentations: name -> (num_envs,) tensor, (num_envs, 3) for
        ``channel_gain``. Can be read, e.g. as privileged observations, or overwritten in place."""
        for name, value in cfg.to_dict().items():
            if value is None:
                continue
            low, high = value
            if low > high:
                raise ValueError(f"Invalid range of '{name}': {value}.")
            if name in ("gamma", "scale") and low <= 0:
                raise ValueError(f"'{name}' must be positive, got {value}.")
            if name in ("contrast", "saturation", "channel_gain", "blur_sigma_px", "noise_std") and low < 0:
                raise ValueError(f"'{name}' must not be negative, got {value}.")
            shape = (num_envs, 3) if name == "channel_gain" else (num_envs,)
            self.parameters[name] = torch.empty(shape, device=device)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None):
        """Draws new parameters for the given envs (all if None)."""
        index = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        for name, values in self.parameters.items():
            low, high = getattr(self.cfg, name)
            values[index] = low + torch.rand_like(values[index]) * (high - low)

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Augments the images (``tactile_rgb`` or ``marker_motion_image``).

        Args:
            images: Float images (num_envs, height, width, 3) with values in [0, 1], one per env.

        Returns:
            A new tensor of the same shape, dtype and device, with values in [0, 1].
        """
        if images.ndim != 4 or images.shape[0] != self.num_envs or images.shape[3] != 3:
            raise ValueError(f"Expected images of shape ({self.num_envs}, H, W, 3), got {tuple(images.shape)}.")
        if not images.is_floating_point():
            raise ValueError(f"Expected float images in [0, 1], got dtype {images.dtype}.")
        params = {name: values.to(images) for name, values in self.parameters.items()}
        # (N, 3, H, W); a copy, so that the input is never modified
        out = images.permute(0, 3, 1, 2).clone()

        if self.is_geometric:
            out = self._transform(out, params)
        if "blur_sigma_px" in params:
            out = self._blur(out, params["blur_sigma_px"])
        if "channel_gain" in params:
            out = out * params["channel_gain"][:, :, None, None]
        if "contrast" in params:
            mean = out.mean(dim=(2, 3), keepdim=True)
            out = mean + params["contrast"][:, None, None, None] * (out - mean)
        if "saturation" in params:
            weights = out.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
            gray = (out * weights).sum(dim=1, keepdim=True)
            out = gray + params["saturation"][:, None, None, None] * (out - gray)
        if "brightness" in params:
            out = out + params["brightness"][:, None, None, None]
        if "gamma" in params:
            out = out.clamp(0.0, 1.0) ** params["gamma"][:, None, None, None]
        if "noise_std" in params:
            out = out + params["noise_std"][:, None, None, None] * torch.randn_like(out)
        return out.clamp(0.0, 1.0).permute(0, 2, 3, 1)

    @property
    def is_geometric(self) -> bool:
        """Whether the augmentation moves the picture (contact imprint, shading, marker dots), i.e. shift, rotation or
        scale are enabled.

        If True, pixel positions such as markers have to be moved with :meth:`transform_points` to still match the
        augmented image. If False, only the pixel values change (color, blur, noise) and positions stay valid.
        """
        return any(name in self.parameters for name in ("shift_x_px", "shift_y_px", "rotation_deg", "scale"))

    def transform_points(self, points: torch.Tensor, img_res: tuple[int, int]) -> torch.Tensor:
        """Moves marker positions (or other points) like :meth:`__call__` moves the image content (scale, rotation,
        shift). Color, blur and noise do not affect positions.

        Args:
            points: (num_envs, ..., 2) as (x, y) pixel indices of images of size ``img_res``. Not modified.
            img_res: (width, height) of the augmented images.
        """
        # one value per env, broadcast over the point dimensions
        params = {
            name: values.to(points).view(-1, *([1] * (points.ndim - 2)))
            for name, values in self.parameters.items()
            if name in ("shift_x_px", "shift_y_px", "rotation_deg", "scale")
        }
        center = points.new_tensor([(img_res[0] - 1) / 2, (img_res[1] - 1) / 2])
        x, y = (points - center).unbind(-1)
        angle = params.get("rotation_deg", points.new_zeros(())) * (math.pi / 180.0)
        scale = params.get("scale", 1.0)
        cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
        out = torch.stack((cos * x - sin * y, sin * x + cos * y), dim=-1) + center
        for axis, name in enumerate(("shift_x_px", "shift_y_px")):
            if name in params:
                out[..., axis] += params[name]
        return out

    def _transform(self, images: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
        """Zooms and rotates around the center, then shifts (N, 3, H, W) (bilinear, border repeated)."""
        n, _, h, w = images.shape
        zeros = images.new_zeros(n)
        angle = params.get("rotation_deg", zeros) * (math.pi / 180.0)
        scale = params.get("scale", zeros + 1.0)
        shift_x = params.get("shift_x_px", zeros)
        shift_y = params.get("shift_y_px", zeros)
        # affine_grid maps output to input positions, i.e. it needs the inverse transform
        cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
        offset_x = -(cos * shift_x + sin * shift_y)
        offset_y = sin * shift_x - cos * shift_y
        # normalized coordinates ([-1, 1] along both axes): correct for the aspect ratio
        theta = torch.stack([cos, sin * h / w, offset_x * 2.0 / w, -sin * w / h, cos, offset_y * 2.0 / h], dim=-1).view(
            n, 2, 3
        )
        grid = F.affine_grid(theta, list(images.shape), align_corners=False)
        return F.grid_sample(images, grid, padding_mode="border", align_corners=False)

    def _blur(self, images: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Separable Gaussian blur of (N, 3, H, W) with one sigma per env."""
        n, c, h, w = images.shape
        # kernel size from the configured limit, so that it does not depend on the drawn values
        radius = math.ceil(3.0 * max(self.cfg.blur_sigma_px[1], sigma.max().item()))
        if radius == 0:
            return images
        x = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
        kernel = torch.exp(-0.5 * (x / sigma.clamp(min=1e-3)[:, None]) ** 2)
        kernel = (kernel / kernel.sum(dim=1, keepdim=True)).repeat_interleave(c, dim=0)
        # one group per env and channel
        out = images.reshape(1, n * c, h, w)
        out = F.conv2d(F.pad(out, (radius, radius, 0, 0), mode="replicate"), kernel[:, None, None, :], groups=n * c)
        out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode="replicate"), kernel[:, None, :, None], groups=n * c)
        return out.reshape(n, c, h, w)
