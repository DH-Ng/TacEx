# SPDX-License-Identifier: GPL-3.0-only
"""Geometry, network and surface integration shared by the surface reconstruction scripts (no Isaac imports).

Conventions
-----------
- Camera frame: x along image columns, y along image rows, z along the viewing direction (towards the indenter).
- Pixel coordinates are array indices, i.e. the center of pixel (u, v) is at (u, v).
- Height map (mm): camera depth minus the distance to the highest point of the undeformed gel. Negative values are
  closer to the camera.
- Gel map (mm): height of the undeformed gel, 0 at its highest point (0 everywhere for a flat gel). An object
  touches the gel where its height is below the gel map.
- Rest height (mm): the undeformed gel as Taxim renders it (the gel map after Taxim's smoothing).
- Gradients (gx, gy), dimensionless: change of height per pixel step along u/v, divided by the metric size of a pixel
  at the gel surface. This is what a tactile image encodes per pixel and what integrates back to the height map
  without perspective corrections. Same meaning as the gradients of ``gs_sdk``.
- The network maps (b, g, r, x, y) to the gradient angles ``atan(gx), atan(gy)``, same layout and architecture as
  ``gs_sdk``'s ``BGRXYMLPNet``. Images are BGR; ``gsrobotics`` delivers RGB frames, which have to be converted.

Source: the network architecture, its input features, the gradient convention, the correction with the background
prediction and the real calibration data format follow GelSight SDK (``gs_sdk``,
https://github.com/joehjhuang/gs_sdk, GPL-3.0) by Hung-Jui Huang and Ruihan Gao.
"""

from __future__ import annotations

import numpy as np
import torch
from dataclasses import asdict, dataclass
from functools import lru_cache
from scipy import ndimage
from torch import nn

DEFAULT_ROOT = "outputs/surface_reconstruction"


@dataclass
class CameraModel:
    """Pinhole model of the sensor camera."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    """Principal point in continuous image coordinates (pixel (0, 0) spans [0, 1])."""
    gel_distance_mm: float
    """Distance from the camera to the undeformed gel surface."""

    @property
    def pixel_size_mm(self) -> tuple[float, float]:
        """Metric size (x, y) of a pixel at the gel surface."""
        return self.gel_distance_mm / self.fx, self.gel_distance_mm / self.fy

    def rays(self) -> tuple[np.ndarray, np.ndarray]:
        """x/z and y/z of the viewing ray through every pixel center, each of shape (height, width)."""
        u, v = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        return (u - self.cx) / self.fx, (v - self.cy) / self.fy

    def project_to_pixel(self, x_mm: float, y_mm: float, z_mm: float) -> tuple[float, float]:
        """Pixel coordinates of a point in the camera frame."""
        return self.fx * x_mm / z_mm + self.cx - 0.5, self.fy * y_mm / z_mm + self.cy - 0.5

    def to_dict(self) -> dict:
        return asdict(self)


def annotate_sphere(cam: CameraModel, center_mm: np.ndarray, radius_mm: float, gel_map_mm: np.ndarray) -> dict:
    """Ground truth of a sphere indentation, computed analytically from the sphere pose.

    Args:
        cam: The sensor camera.
        center_mm: Sphere center in the camera frame (x, y, z).
        radius_mm: Sphere radius.
        gel_map_mm: (H, W) undeformed gel.

    Returns:
        dict with ``center_px`` and ``contact_radius_px`` (circle in which the sphere intersects the plane at the
        gel height below its center; the exact contact outline for a flat gel), ``contact_mask`` (sphere below the
        gel), ``depth_mm`` (largest penetration into the gel), ``height_mm`` (H, W; sphere surface as seen by the
        camera, 0 where it is not in front of the reference plane) and ``gradients`` (H, W, 2; of that surface).
    """
    center = np.asarray(center_mm, dtype=np.float64)
    rx, ry = cam.rays()
    d = cam.gel_distance_mm
    # intersect the ray t * (rx, ry, 1) with the sphere (t is the depth)
    a = rx**2 + ry**2 + 1.0
    b = -2.0 * (rx * center[0] + ry * center[1] + center[2])
    c = center @ center - radius_mm**2
    disc = b**2 - 4.0 * a * c
    hit = disc > 0
    t = np.where(hit, (-b - np.sqrt(np.where(hit, disc, 0.0))) / (2.0 * a), np.inf)
    contact = t < d

    height = np.where(contact, t - d, 0.0)
    gradients = np.zeros((cam.height, cam.width, 2))
    z = t[contact]
    nx = z * rx[contact] - center[0]
    ny = z * ry[contact] - center[1]
    nz = z - center[2]
    # metric surface slope dz/dx, dz/dy, converted to height change per pixel (perspective projection)
    sx, sy = -nx / nz, -ny / nz
    scale = (z / d) / (1.0 - sx * rx[contact] - sy * ry[contact])
    gradients[contact] = np.stack([sx * scale, sy * scale], axis=-1)

    # gel height below the sphere center
    center_px = np.array(cam.project_to_pixel(center[0], center[1], d))
    u = int(np.clip(round(center_px[0]), 0, cam.width - 1))
    v = int(np.clip(round(center_px[1]), 0, cam.height - 1))
    plane = d + float(gel_map_mm[v, u])
    center_px = np.array(cam.project_to_pixel(center[0], center[1], plane))
    contact_radius_mm = np.sqrt(max(radius_mm**2 - (center[2] - plane) ** 2, 0.0))
    penetration = np.where(contact, gel_map_mm - height, 0.0)
    return {
        "center_px": center_px,
        "contact_radius_px": contact_radius_mm * cam.fx / plane,
        "contact_mask": penetration > 0,
        "depth_mm": float(max(penetration.max(), 0.0)),
        "height_mm": height.astype(np.float32),
        "gradients": gradients.astype(np.float32),
    }


def annotate_circle(
    shape: tuple[int, int],
    center_px: np.ndarray,
    contact_radius_px: float,
    ball_diameter_mm: float,
    mm_per_pixel: float,
    margin_px: float = 0.0,
) -> dict:
    """Ground truth of a real ball press from its contact circle in an image of size ``shape`` (H, W).

    Returns:
        dict with ``contact`` (contact circle), ``mask`` (contact circle shrunk by ``margin_px``), ``gradients`` (H, W, 2) of the ball,
        ``height_mm`` (H, W; 0 on and outside the contact circle) and ``depth_mm``; the latter three are only
        meaningful inside the mask. ``valid`` is False if the circle is larger than the ball.
    """
    xx, yy = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    dx, dy = xx - center_px[0], yy - center_px[1]
    dist2 = dx**2 + dy**2
    ball_radius = ball_diameter_mm / mm_per_pixel / 2.0
    valid = contact_radius_px < ball_radius
    mask = dist2 < max(contact_radius_px - margin_px, 0.0) ** 2
    contact = (dist2 < contact_radius_px**2) & valid
    dz = np.sqrt(np.maximum(ball_radius**2 - dist2, 1e-6))
    edge = np.sqrt(max(ball_radius**2 - contact_radius_px**2, 0.0))
    return {
        "valid": valid,
        "mask": mask & valid,
        "contact": contact,
        "gradients": np.dstack([dx / dz, dy / dz]),
        "height_mm": np.where(contact, -(dz - edge) * mm_per_pixel, 0.0),
        "depth_mm": float((ball_radius - edge) * mm_per_pixel),
    }


def gradients_from_height(cam: CameraModel, height_mm: np.ndarray) -> np.ndarray:
    """Finite difference gradients (H, W, 2) of a height map (H, W), in the convention of this module."""
    px, py = cam.pixel_size_mm
    return np.stack([np.gradient(height_mm, axis=1) / px, np.gradient(height_mm, axis=0) / py], axis=-1)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _blur(images: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of images (B, C, H, W), mirroring at the borders (as ``scipy.ndimage.gaussian_filter``)."""
    radius = int(4.0 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=images.dtype, device=images.device)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = (kernel / kernel.sum()).expand(images.shape[1], 1, 1, -1)
    for dim in (2, 3):
        size = images.shape[dim]
        edges = images.narrow(dim, 0, radius).flip(dim), images.narrow(dim, size - radius, radius).flip(dim)
        padded = torch.cat([edges[0], images, edges[1]], dim=dim)
        weights = kernel.transpose(2, 3) if dim == 2 else kernel
        images = torch.nn.functional.conv2d(padded, weights, groups=images.shape[1])
    return images


def no_contact_mask_torch(
    image: torch.Tensor, background: torch.Tensor, threshold: float = 8.0, sigma_px: float = 2.0, dilate_px: int = 8
) -> torch.Tensor:
    """:func:`no_contact_mask` for float images (H, W, 3) in 8 bit levels, on their device."""
    difference = _blur((image - background).permute(2, 0, 1)[None], sigma_px)
    changed = (torch.linalg.vector_norm(difference, dim=1, keepdim=True) > threshold).float()
    size = 2 * dilate_px + 1
    return torch.nn.functional.max_pool2d(changed, size, stride=1, padding=dilate_px)[0, 0] == 0


def no_contact_mask(
    image_bgr: np.ndarray,
    background_bgr: np.ndarray,
    threshold: float = 8.0,
    sigma_px: float = 2.0,
    dilate_px: int = 8,
    device: str | None = None,
) -> np.ndarray:
    """Pixels (H, W) where a uint8 tactile image looks like the no-contact image.

    A pixel changed if the color difference to the background, smoothed with ``sigma_px``, exceeds ``threshold`` (8 bit
    levels). Changed regions are grown by ``dilate_px``.
    """
    device = device or default_device()
    image, background = (torch.tensor(a, dtype=torch.float32, device=device) for a in (image_bgr, background_bgr))
    return no_contact_mask_torch(image, background, threshold, sigma_px, dilate_px).cpu().numpy()


def contact_mask(
    height_mm: np.ndarray | torch.Tensor,
    rest_height_mm: np.ndarray | torch.Tensor,
    changed: np.ndarray | torch.Tensor | None = None,
    min_depth_mm: float = 0.15,
    sigma_px: float = 1.0,
) -> np.ndarray:
    """Pixels (H, W) of a reconstructed height map where the object touches the gel.

    A reconstruction shows the gel, which also slopes down around an object. There it flattens out towards the rest
    gel, while on the (convex) parts of an object it curves like a bowl. A pixel is in contact if the surface, smoothed
    with ``sigma_px``, curves like a bowl (positive Laplacian) and is deformed by more than ``min_depth_mm``. Small
    specks are removed and enclosed holes filled. Only an estimate: shallower contacts, flat faces and concave parts
    of an object can be missed. ``changed`` (H, W) restricts it, e.g. to ``~no_contact_mask(...)``.
    """
    if not torch.is_tensor(height_mm):
        height_mm = torch.tensor(height_mm, dtype=torch.float32)
    rest = torch.as_tensor(rest_height_mm, dtype=torch.float32, device=height_mm.device)
    deformation = height_mm - rest
    smooth = _blur(deformation[None, None], sigma_px)
    padded = torch.nn.functional.pad(smooth, (1, 1, 1, 1), mode="replicate")
    laplacian = (
        padded[..., 1:-1, 2:] + padded[..., 1:-1, :-2] + padded[..., 2:, 1:-1] + padded[..., :-2, 1:-1] - 4.0 * smooth
    )
    mask = (laplacian[0, 0] > 0) & (deformation < -min_depth_mm)
    if changed is not None:
        mask &= torch.as_tensor(changed, device=mask.device)
    # opening with a 3x3 square
    opened = -torch.nn.functional.max_pool2d(-mask[None, None].float(), 3, stride=1, padding=1)
    opened = torch.nn.functional.max_pool2d(opened, 3, stride=1, padding=1)[0, 0] > 0
    return ndimage.binary_fill_holes(opened.cpu().numpy())


def _dct_matrix(n: int, device: torch.device) -> torch.Tensor:
    """Orthonormal DCT-II matrix (n, n)."""
    k = torch.arange(n, dtype=torch.float64)[:, None]
    matrix = torch.cos(torch.pi * k * (torch.arange(n, dtype=torch.float64) + 0.5) / n) * (2.0 / n) ** 0.5
    matrix[0] /= 2.0**0.5
    return matrix.float().to(device)


class PoissonSolver:
    """Least squares surface from height differences (Poisson equation, Neumann boundary), solved with a DCT.

    Differentiable, for batches of images of size (height, width) on ``device``.
    """

    def __init__(self, height: int, width: int, device: str | torch.device):
        device = torch.device(device)
        self.rows, self.cols = _dct_matrix(height, device), _dct_matrix(width, device)
        angle_y = torch.pi * torch.arange(height, device=device) / height
        angle_x = torch.pi * torch.arange(width, device=device) / width
        self.eig = 2.0 * torch.cos(angle_x)[None, :] + 2.0 * torch.cos(angle_y)[:, None] - 4.0
        self.eig[0, 0] = 1.0

    def __call__(self, steps_x: torch.Tensor, steps_y: torch.Tensor) -> torch.Tensor:
        """Surfaces (B, H, W) with zero mean from height differences per pixel step along columns and rows."""
        dx = 0.5 * (steps_x[..., :, 1:] + steps_x[..., :, :-1])
        dy = 0.5 * (steps_y[..., 1:, :] + steps_y[..., :-1, :])
        pad = torch.nn.functional.pad
        div = torch.diff(pad(dx, (1, 1)), dim=-1) + torch.diff(pad(dy, (0, 0, 1, 1)), dim=-2)
        coeff = self.rows @ div @ self.cols.T / self.eig
        coeff[..., 0, 0] = 0.0
        return self.rows.T @ coeff @ self.cols


@lru_cache(maxsize=8)
def poisson_solver(height: int, width: int, device: str) -> PoissonSolver:
    return PoissonSolver(height, width, device)


def integrate_gradients_torch(
    pixel_size_mm: tuple[float, float],
    gradients: torch.Tensor,
    rest_height_mm: torch.Tensor,
    rest_gradients: torch.Tensor,
    threshold: float = 0.03,
    border_px: int = 12,
    no_contact: torch.Tensor | None = None,
) -> torch.Tensor:
    """:func:`integrate_gradients` for tensors on one device."""
    if no_contact is not None:
        gradients = torch.where(no_contact[..., None], rest_gradients, gradients)
    h, w = gradients.shape[:2]
    px, py = pixel_size_mm
    height = poisson_solver(h, w, str(gradients.device))(gradients[..., 0] * px, gradients[..., 1] * py)

    border = torch.ones((h, w), dtype=torch.bool, device=gradients.device)
    border[border_px:-border_px, border_px:-border_px] = False
    reference = border & (torch.linalg.vector_norm(gradients - rest_gradients, dim=-1) < threshold)
    if reference.sum() < 0.05 * border.sum():
        reference = border
    return height - torch.quantile((height - rest_height_mm)[reference], 0.5)


def integrate_gradients(
    cam: CameraModel,
    gradients: np.ndarray,
    rest_height_mm: np.ndarray,
    threshold: float = 0.03,
    border_px: int = 12,
    no_contact: np.ndarray | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Height map (H, W) in mm from gradients (H, W, 2): least squares (Poisson, Neumann boundary) via DCT.

    The unknown constant offset is chosen such that undeformed regions agree with the rest gel (median difference
    of 0). Undeformed pixels are those near the image border whose gradient is within ``threshold`` of the rest
    gel's gradient (the whole border if there are too few of them).

    Gradients of the ``no_contact`` pixels (H, W; see :func:`no_contact_mask`) are replaced by the rest gel's, so that
    small network errors there do not accumulate to a drift of the surface.

    Runs on ``device`` (default: the GPU if available).
    """
    device = device or default_device()

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.tensor(array, dtype=torch.float32, device=device)

    height = integrate_gradients_torch(
        cam.pixel_size_mm,
        tensor(gradients),
        tensor(rest_height_mm),
        tensor(gradients_from_height(cam, rest_height_mm)),
        threshold,
        border_px,
        None if no_contact is None else torch.tensor(no_contact, device=device),
    )
    return height.cpu().numpy()


def image_features(image_bgr: np.ndarray) -> np.ndarray:
    """(H, W, 5) features (b, g, r, x, y) in [0, 1] of a uint8 BGR image (as ``gs_sdk.image2bgrxys``)."""
    h, w = image_bgr.shape[:2]
    xx, yy = np.meshgrid(
        np.linspace(0, 1, w, endpoint=False, dtype=np.float32),
        np.linspace(0, 1, h, endpoint=False, dtype=np.float32),
    )
    return np.dstack([image_bgr.astype(np.float32) / 255.0, xx, yy])


class BGRXYMLPNet(nn.Module):
    """Per pixel MLP (b, g, r, x, y) -> (atan(gx), atan(gy)). State dict compatible with ``gs_sdk``."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(5, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 32)
        self.fc4 = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return self.fc4(x)


class ContextNet(nn.Module):
    """:class:`BGRXYMLPNet` refined with the surrounding pixels, for ``train_through_solver.py``.

    A per pixel network cannot tell a slope of the object from the same slope of the gel around the contact. Dilated
    convolutions (receptive field of 129 px) correct its gradient angles and gate them off outside the contact.
    """

    def __init__(self, channels: int = 24, dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 1)):
        super().__init__()
        self.base = BGRXYMLPNet()
        layers, inputs = [], 10
        for dilation in dilations:
            layers += [nn.Conv2d(inputs, channels, 3, padding=dilation, dilation=dilation), nn.ReLU()]
            inputs = channels
        self.context = nn.Sequential(*layers)
        # correction (2) and gate (1); starts as the base network with an open gate
        self.head = nn.Conv2d(channels, 3, 1)
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([0.0, 0.0, 4.0]))

    def forward(self, features: torch.Tensor, background: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gradient angles (B, H, W, 2) and gate logits (B, H, W) from features (B, H, W, 5) of images and the
        colors (B, H, W, 3) of their no-contact images, in [0, 1]."""
        base = self.base(features)
        difference = 4.0 * (features[..., :3] - background)
        inputs = torch.cat([features - 0.5, difference, base], dim=-1).permute(0, 3, 1, 2)
        out = self.head(self.context(inputs)).permute(0, 2, 3, 1)
        return (base + out[..., :2]) * torch.sigmoid(out[..., 2:]), out[..., 2]


def save_model(net: nn.Module, path) -> None:
    """Per pixel networks are saved as plain state dict (as ``gs_sdk``), others with their architecture."""
    if isinstance(net, ContextNet):
        torch.save({"architecture": "context", "state_dict": net.state_dict()}, path)
    else:
        torch.save(net.state_dict(), path)


def load_model(path, device: str) -> nn.Module:
    """Network of a file of :func:`save_model` or a ``gs_sdk`` model, in evaluation mode."""
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get("architecture") == "context":
        net, data = ContextNet(), data["state_dict"]
    else:
        net = BGRXYMLPNet()
    net.load_state_dict(data)
    return net.to(device).eval()


@torch.no_grad()
def predict_gradients_torch(
    net: nn.Module, features: torch.Tensor, background: torch.Tensor | None = None
) -> torch.Tensor:
    """Gradients (H, W, 2) from features (H, W, 5) on the network's device. A :class:`ContextNet` also needs the
    colors (H, W, 3) of the no-contact image in [0, 1]."""
    if isinstance(net, ContextNet):
        if background is None:
            raise ValueError("This model needs the no-contact image.")
        angles = net(features[None], background[None])[0][0]
    else:
        angles = net(features.reshape(-1, 5)).reshape(*features.shape[:2], 2)
    return torch.tan(angles.clamp(-1.5, 1.5))


def predict_gradients(
    net: nn.Module, image_bgr: np.ndarray, device: str, background_bgr: np.ndarray | None = None
) -> np.ndarray:
    """Gradients (H, W, 2) of a uint8 BGR tactile image. A :class:`ContextNet` also needs the no-contact image."""
    features = torch.from_numpy(image_features(image_bgr)).to(device)
    background = None
    if background_bgr is not None:
        background = torch.from_numpy(background_bgr.astype(np.float32) / 255.0).to(device)
    return predict_gradients_torch(net, features, background).cpu().numpy()


class Reconstructor:
    """Reconstruction of a stream of images of one sensor; everything between upload and result stays on the device.

    Subtracts the prediction on the background image, sets the gradients of untouched pixels to the rest gel's
    (``bg_threshold`` None to disable) and integrates them.
    """

    def __init__(
        self,
        net: nn.Module,
        cam: CameraModel,
        background_bgr: np.ndarray,
        rest_height_mm: np.ndarray,
        device: str | None = None,
        bg_threshold: float | None = 8.0,
        bias_correction: bool = True,
    ):
        self.device = device or default_device()
        self.net = net.to(self.device).eval()
        self.pixel_size_mm, self.bg_threshold = cam.pixel_size_mm, bg_threshold
        self.rest = torch.tensor(rest_height_mm, dtype=torch.float32, device=self.device)
        self.rest_gradients = torch.tensor(
            gradients_from_height(cam, rest_height_mm), dtype=torch.float32, device=self.device
        )
        grid = image_features(np.zeros_like(background_bgr))[..., 3:]
        self.grid = torch.from_numpy(grid.copy()).to(self.device)
        self.background = torch.tensor(background_bgr, dtype=torch.float32, device=self.device)
        self.bias = 0.0
        if bias_correction:
            self.bias = self._predict(self.background) - self.rest_gradients

    def _predict(self, image: torch.Tensor) -> torch.Tensor:
        features = torch.cat([image / 255.0, self.grid], dim=-1)
        return predict_gradients_torch(self.net, features, self.background / 255.0)

    @torch.no_grad()
    def reconstruct(self, image_bgr: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Gradients (H, W, 2) and height map (H, W) in mm, as tensors on the device."""
        image = torch.from_numpy(image_bgr).to(self.device).float()
        gradients = self._predict(image) - self.bias
        mask = None
        if self.bg_threshold is not None:
            mask = no_contact_mask_torch(image, self.background, self.bg_threshold)
        height = integrate_gradients_torch(
            self.pixel_size_mm, gradients, self.rest, self.rest_gradients, no_contact=mask
        )
        return gradients, height

    def contact(self, image_bgr: np.ndarray, height: torch.Tensor | np.ndarray) -> np.ndarray:
        """:func:`contact_mask` (H, W) of the height map reconstructed from an image."""
        changed = None
        if self.bg_threshold is not None:
            image = torch.from_numpy(image_bgr).to(self.device).float()
            changed = ~no_contact_mask_torch(image, self.background, self.bg_threshold)
        height = torch.as_tensor(height, dtype=torch.float32, device=self.device)
        return contact_mask(height, self.rest, changed)

    def __call__(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """As :meth:`reconstruct`, as numpy arrays."""
        gradients, height = self.reconstruct(image_bgr)
        return gradients.cpu().numpy(), height.cpu().numpy()
