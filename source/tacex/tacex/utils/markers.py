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
    radius_px: float | torch.Tensor = 3.0,
    softness_px: float = 0.55,
    visible: torch.Tensor | None = None,
    deformation: torch.Tensor | None = None,
    opacity: float | torch.Tensor = 1.0,
    texture: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draws markers as dark, soft edged dots on white images, for all envs at once.

    A batched version of ``FOTSMarkerSimulator.draw_markers``; with the default radius and softness the images are
    close to, but not identical with, its images.

    Args:
        positions: (N, M, 2) marker pixels [x, y]; integer values are pixel centers. Non-finite positions are skipped.
        image_size: (width, height) of the images.
        radius_px: Radius of the dots, or one per marker (N, M).
        softness_px: Width of the edge: standard deviation of the blur of the disk.
        visible: (N, M) bool, markers which are False are not drawn.
        deformation: (N, M, 2, 2) invertible matrices which map the round dot to its shape.
        opacity: Opacity of the dots in [0, 1], or one per marker (N, M).
        texture: (M, T, T) factors of the opacity inside each marker, covering the square [-radius, radius] of the
            round dot, i.e. it moves and deforms with the dot.

    Returns:
        Images (N, height, width) in [0, 1]: 1 = background, 0 = marker. Overlapping dots do not add up.
    """
    radius = torch.as_tensor(radius_px, dtype=torch.float32, device=positions.device)
    if bool((radius <= 0).any()) or softness_px <= 0:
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
    stretch = 1.0
    if deformation is not None and num_markers > 0:
        # largest singular value of a 2x2 matrix, closed form (much faster than an SVD)
        a, b, c, d = deformation.flatten(-2).unbind(-1)
        stretch = float((torch.hypot(a + d, c - b) + torch.hypot(a - d, b + c)).max()) / 2.0
    reach = math.ceil(stretch * (float(radius.max() if radius.numel() else 0.0) + 3.0 * softness_px))
    steps = torch.arange(-reach, reach + 1, device=device)
    offsets = torch.cartesian_prod(steps, steps)  # (P, 2)
    # drop the corners: markers are within 0.71 px of the patch center
    offsets = offsets[offsets.float().norm(dim=-1) <= reach + 0.71]
    pixels = positions.round().long()[:, :, None, :] + offsets  # (N, M, P, 2)
    delta = pixels - positions[:, :, None, :]
    if deformation is not None:
        # the pixel in the frame of the round dot
        a, b, c, d = deformation.float().flatten(-2)[:, :, None].unbind(-1)  # each (N, M, 1)
        x, y = delta.unbind(-1)
        delta = torch.stack([d * x - b * y, a * y - c * x], dim=-1) / (a * d - b * c)[..., None]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    coverage = 0.5 * torch.erfc((distance - radius[..., None]) / (math.sqrt(2.0) * softness_px))
    coverage = coverage * torch.as_tensor(opacity, dtype=torch.float32, device=device)[..., None]
    if texture is not None:
        size = texture.shape[-1]
        x, y = ((delta / radius[..., None, None] + 1.0) / 2.0 * (size - 1)).round().long().clamp(0, size - 1).unbind(-1)
        coverage = coverage * texture[torch.arange(num_markers, device=device).view(1, -1, 1), y, x]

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


@configclass
class MarkerImageCfg:
    """Appearance of the dots of the ``marker_motion_image`` output.

    Size, color, speckle and fringes are fitted to an image of a GelSight Mini with marker gel. Lengths are pixels of a
    320 px wide image and are scaled with the width of the marker simulator's ``tactile_img_res``.
    """

    advanced: bool = False
    """False: plain round dots (:attr:`radius_px`, :attr:`softness_px`, :attr:`color`, :attr:`opacity`), the fastest.
    True: also the contact effects, :attr:`variation`, :attr:`speckle` and :attr:`fringes`, each of which can be
    switched off."""

    radius_px: float = 6.4
    softness_px: float = 1.0
    """Width of the blurred edge."""
    color: tuple[float, float, float] = (0.115, 0.143, 0.128)
    """RGB in [0, 1]."""
    opacity: float = 1.0

    variation: bool = True
    """Gives every dot its own size, opacity and shape. Fixed per marker (``seed``), i.e. the same in all envs and
    frames, like the printed dots of one gel."""
    radius_variation: float = 0.07
    """Max. relative change of the radius (+-)."""
    opacity_variation: float = 0.15
    """Max. reduction of the opacity."""
    shape_variation: float = 0.08
    """Max. relative deviation from a circle."""
    seed: int = 0

    speckle: bool = True
    """Bright specks inside the dots (uneven print and glints). Fixed per marker (``seed``)."""
    speckle_strength: float = 0.5
    """Max. transparency of a speck."""

    fringes: bool = True
    """Colored fringes next to the dots: their shadows from the differently colored lights."""
    fringe_offsets_px: tuple = ((0.4, 3.2), (-4.0, -0.6), (0.0, -4.0))
    """Shift (x right, y down) of the shadow in the R, G and B channel."""
    fringe_strengths: tuple[float, float, float] = (0.26, 0.19, 0.2)
    """Dimming of the R, G and B channel in its shadow."""

    indentation_growth: float = 0.08
    """Relative growth of the radius per mm of indentation (the dot moves towards the camera). 0 disables it."""
    strain_scale: float = 1.0
    """Dots are deformed like the gel around them, estimated from the motion of the neighbor markers: they stretch,
    shear and grow in the surface plane. A uniform shift does not deform them. 0 disables it."""
    max_strain: float = 0.3


def marker_strain(marker_motion: torch.Tensor, num_neighbors: int = 4) -> torch.Tensor:
    """Local displacement gradient (N, M, 2, 2) of the gel at every marker, from the motion of its neighbors.

    A least squares fit of ``current_offset = (I + strain) @ initial_offset`` over the nearest neighbors. 0 for a
    uniform translation.
    """
    initial, current = marker_motion[:, 0].float(), marker_motion[:, 1].float()
    num, num_markers = initial.shape[:2]
    k = min(num_neighbors, num_markers - 1)
    if k < 1:
        return initial.new_zeros(num, num_markers, 2, 2)
    distance = torch.cdist(initial, initial)
    distance.diagonal(dim1=1, dim2=2).fill_(torch.inf)
    neighbors = distance.topk(k, largest=False).indices  # (N, M, k)
    env = torch.arange(num, device=initial.device)[:, None, None]
    offsets = initial[env, neighbors] - initial[:, :, None]
    change = current[env, neighbors] - current[:, :, None] - offsets
    normal = offsets.transpose(-1, -2) @ offsets + 1e-3 * torch.eye(2, device=initial.device)
    return torch.nan_to_num(change.transpose(-1, -2) @ offsets @ torch.linalg.inv(normal))


def render_marker_image(
    marker_motion: torch.Tensor,
    images: torch.Tensor,
    img_res: tuple[int, int],
    cfg: MarkerImageCfg,
    height_map: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Draws the current markers onto tactile images, with the appearance and contact effects of ``cfg``.

    Args:
        marker_motion: (N, 2, M, 2) like the ``marker_motion`` output.
        images: (N, height, width, 3) in [0, 1]. Not modified.
        img_res: (width, height) the marker positions refer to.
        cfg: Appearance of the dots.
        height_map: (N, h, w) like the ``height_map`` output (mm, negative = indented), showing the same view as the
            images. Without it the dots do not grow with indentation.
        chunk_size: Envs rendered at once, limits the memory.

    Returns:
        New images (N, height, width, 3) on the device of ``images``.
    """
    out = images.clone()
    for start in range(0, len(images), chunk_size):
        chunk = slice(start, start + chunk_size)
        alpha = _marker_alpha(
            marker_motion[chunk].to(out.device).float(),
            img_res,
            cfg,
            None if height_map is None else height_map[chunk].to(out.device).float(),
        )
        if alpha.shape[1:] != out.shape[1:3]:
            alpha = F.interpolate(alpha[:, None], size=out.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
        alpha = alpha.to(out.dtype)
        out[chunk].lerp_(out.new_tensor(cfg.color), alpha[..., None])
        if cfg.advanced and cfg.fringes:
            scale = out.shape[2] / 320.0
            for channel, ((dx, dy), strength) in enumerate(zip(cfg.fringe_offsets_px, cfg.fringe_strengths)):
                shadow = _shift(alpha, dx * scale, dy * scale)
                out[chunk][..., channel].mul_(1.0 - strength * shadow * (1.0 - alpha))
    return out


def _shift(images: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    """Images (N, height, width) moved by (dx, dy) pixels (bilinear, zeros move in)."""
    for dim, amount in ((-1, dx), (-2, dy)):
        whole = math.floor(amount)
        fraction = amount - whole
        moved = []
        for step in (whole, whole + 1):
            # negative padding crops
            pad = (step, -step, 0, 0) if dim == -1 else (0, 0, step, -step)
            moved.append(F.pad(images, pad))
        images = torch.lerp(moved[0], moved[1], fraction)
    return images


def _marker_alpha(
    marker_motion: torch.Tensor, img_res: tuple[int, int], cfg: MarkerImageCfg, height_map: torch.Tensor | None
) -> torch.Tensor:
    """Coverage (N, height, width) of the dots in images of size ``img_res``."""
    device = marker_motion.device
    positions = marker_motion[:, 1]
    num, num_markers = positions.shape[:2]
    scale = img_res[0] / 320.0

    if not cfg.advanced:
        return 1.0 - render_markers(
            positions, img_res, cfg.radius_px * scale, cfg.softness_px * scale, opacity=cfg.opacity
        )

    # size: indentation under each marker
    size = positions.new_ones(num, num_markers)
    if height_map is not None and cfg.indentation_growth != 0 and num_markers > 0:
        grid = (torch.nan_to_num(positions) + 0.5) / positions.new_tensor(img_res) * 2.0 - 1.0
        height = F.grid_sample(height_map[:, None], grid[:, None], padding_mode="border", align_corners=False)[:, 0, 0]
        size = size + cfg.indentation_growth * (-height).clamp(min=0.0)

    strain = (cfg.strain_scale * marker_strain(marker_motion)).clamp(-cfg.max_strain, cfg.max_strain)
    deformation = (torch.eye(2, device=device) + strain) * size[..., None, None]

    opacity = positions.new_full((num_markers,), cfg.opacity)
    radius = positions.new_full((num_markers,), cfg.radius_px * scale)
    if cfg.variation:
        # own generator: independent of the global random state
        random = torch.rand(num_markers, 4, generator=torch.Generator().manual_seed(cfg.seed)).to(device)
        radius = radius * (1.0 + cfg.radius_variation * (2.0 * random[:, 0] - 1.0))
        opacity = opacity * (1.0 - cfg.opacity_variation * random[:, 1])
        # ellipse with a random orientation
        amount, angle = cfg.shape_variation * random[:, 2], 2.0 * math.pi * random[:, 3]
        cos, sin = amount * torch.cos(angle), amount * torch.sin(angle)
        ellipse = torch.stack([1.0 + cos, sin, sin, 1.0 - cos], dim=-1).view(num_markers, 2, 2)
        deformation = deformation @ ellipse

    texture = None
    if cfg.speckle:
        generator = torch.Generator().manual_seed(cfg.seed + 1)
        # random numbers on the CPU (same on every device), the rest on the device (much faster)
        noise = torch.rand(num_markers, 1, 6, 6, generator=generator).to(device)
        noise = F.interpolate(noise, size=(33, 33), mode="bilinear", align_corners=True)[:, 0]
        # the dots have different amounts of specks
        amount = 0.2 + 0.8 * torch.rand(num_markers, 1, 1, generator=generator).to(device)
        texture = 1.0 - cfg.speckle_strength * amount * ((noise - 0.5) / 0.35).clamp(0.0, 1.0)

    return 1.0 - render_markers(
        positions,
        img_res,
        radius_px=radius.expand(num, num_markers),
        softness_px=cfg.softness_px * scale,
        deformation=deformation,
        opacity=opacity.expand(num, num_markers),
        texture=texture,
    )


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

    Randomizes two things: the markers of the gel (offset, rotation, position noise) and the errors of a marker tracker
    (jitter, dropout, false detections). The camera is randomized by
    :class:`~tacex.utils.image_augmentation.TactileImageAugmentationCfg`.

    Each env draws its own values (for :attr:`position_noise_std_px` also the offset of every marker), which are kept
    until the env is reset. Which markers are dropped or wrong, and the jitter, change from call to call.
    """

    offset_x_px: tuple[float, float] | None = None
    """Shift of all markers (initial and current) along x, e.g. a gel mounted off-center.

    A shifted camera (``tactile_image_augmentation.shift_x_px``) changes the positions in the same way, but also moves
    the rest of the image. The sensor does not allow both: with image outputs, use the camera setting. The same holds for
    :attr:`offset_y_px` (``shift_y_px``) and :attr:`rotation_deg` (``rotation_deg``)."""
    offset_y_px: tuple[float, float] | None = None
    """Shift of all markers (initial and current) along y."""
    rotation_deg: tuple[float, float] | None = None
    """Rotation of all markers (initial and current) about the center of the initial positions. Positive turns +x
    towards +y, i.e. clockwise in the image."""
    position_noise_std_px: tuple[float, float] | None = None
    """Standard deviation of a Gaussian offset per marker (initial and current), e.g. printing tolerances of the gel."""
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
            if name.endswith("_std_px") and low < 0:
                raise ValueError(f"'{name}' must not be negative, got {value}.")
            if name.endswith("_prob") and (low < 0 or high > 1):
                raise ValueError(f"'{name}' must be within [0, 1], got {value}.")
            self.parameters[name] = torch.empty(num_envs, device=device)
        # unit offsets (num_envs, M, 2) of position_noise_std_px, created once the number of markers is known
        self._position_noise: torch.Tensor | None = None
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None):
        """Draws new parameters for the given envs (all if None)."""
        index = slice(None) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        for name, values in self.parameters.items():
            low, high = getattr(self.cfg, name)
            values[index] = low + torch.rand_like(values[index]) * (high - low)
        if self._position_noise is not None:
            self._position_noise[index] = torch.randn_like(self._position_noise[index])

    def __call__(self, marker_motion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Augments the marker motion.

        Args:
            marker_motion: (num_envs, 2, M, 2), see module docstring. Not modified.

        Returns:
            The augmented marker motion (new tensor) and a (num_envs, M) bool mask of the visible markers.
        """
        if marker_motion.ndim != 4 or marker_motion.shape[0] != self.num_envs or marker_motion.shape[1::2] != (2, 2):
            raise ValueError(f"Expected shape ({self.num_envs}, 2, M, 2), got {tuple(marker_motion.shape)}.")
        return self.apply_tracking(self.apply_layout(marker_motion))

    def apply_layout(self, marker_motion: torch.Tensor) -> torch.Tensor:
        """Only the changes of the marker layout (noise, rotation, shift), which move initial and current positions.

        Args:
            marker_motion: (num_envs, 2, M, 2). Not modified.
        """
        params = {name: values.to(marker_motion) for name, values in self.parameters.items()}
        out = marker_motion.clone()
        if "position_noise_std_px" in params:
            if self._position_noise is None or self._position_noise.shape[1] != out.shape[2]:
                self._position_noise = torch.randn(self.num_envs, out.shape[2], 2, device=self.device)
            noise = params["position_noise_std_px"][:, None, None] * self._position_noise.to(out)
            out += noise[:, None]
        if "rotation_deg" in params:
            angle = torch.deg2rad(params["rotation_deg"])
            cos, sin = torch.cos(angle), torch.sin(angle)
            rotation = torch.stack((cos, -sin, sin, cos), dim=-1).reshape(-1, 2, 2)
            # middle of the layout: unlike the mean, not moved by markers which are repeated to pad the array
            initial = out[:, :1]
            center = (initial.amin(dim=2, keepdim=True) + initial.amax(dim=2, keepdim=True)) / 2
            out = (out - center) @ rotation[:, None].transpose(-1, -2) + center
        for axis, name in enumerate(("offset_x_px", "offset_y_px")):
            if name in params:
                out[..., axis] += params[name][:, None, None]
        return out

    def apply_tracking(self, marker_motion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Only the errors of a marker tracker (jitter, false detections, dropout). Same returns as :meth:`__call__`."""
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
        return out, visible
