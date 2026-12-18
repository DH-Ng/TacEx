"""Shared debug visualization of the GelSight sensor outputs."""

from __future__ import annotations

import numpy as np
import torch
from collections.abc import Callable

import cv2

from .markers import overlay_markers, render_markers

MIN_WINDOW_WIDTH = 320
"""Smaller images (e.g. a 32x24 height map) are shown in a window of at least this width."""


def to_rgba(
    image: torch.Tensor | np.ndarray,
    value_range: tuple[float, float] = (0.0, 1.0),
    colormap: int | None = None,
) -> np.ndarray:
    """Converts an image of any output to the RGBA uint8 format of the UI.

    Uses numpy and OpenCv and is used for debug_vis with omni.ui (kit).

    Args:
        image: Shape (H, W), (H, W, 1) or (H, W, 3), any dtype.
        value_range: Values which are mapped to 0 and 255. Values outside are clipped.
        colormap: OpenCV colormap (e.g. ``cv2.COLORMAP_VIRIDIS``) for single channel images.

    Returns:
        A contiguous array of shape (H, W, 4).
    """
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    low, high = value_range
    scaled = (image.astype(np.float32) - low) * (255.0 / max(high - low, 1e-9))
    scaled = np.ascontiguousarray(np.clip(scaled, 0, 255).astype(np.uint8))
    if scaled.ndim == 3 and scaled.shape[2] == 3:
        return cv2.cvtColor(scaled, cv2.COLOR_RGB2RGBA)
    gray = scaled.reshape(scaled.shape[:2])
    if colormap is None:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGBA)
    return cv2.cvtColor(cv2.applyColorMap(gray, colormap), cv2.COLOR_BGR2RGBA)


def marker_motion_image(
    marker_motion: torch.Tensor,
    img_res: tuple[int, int],
    tactile_rgb: torch.Tensor | None = None,
    arrow_scale: float = 2.0,
    dot_positions: torch.Tensor | None = None,
) -> np.ndarray:
    """Image of the marker motion of one env: marker dots and arrows for their displacement.

    Args:
        marker_motion: (2, num_markers, 2), i.e. one env of the ``marker_motion`` output.
        img_res: (width, height) the marker positions refer to (``tactile_img_res`` of the marker simulator).
        tactile_rgb: (H, W, 3) in [0, 1], used as background (white if None). Its resolution can differ from
            ``img_res``, the image then has the resolution of ``tactile_rgb``.
        arrow_scale: Arrow length relative to the displacement. 0 draws no arrows.
        dot_positions: (num_markers, 2) positions of the dots. Default: the current positions of ``marker_motion``.
            Set it if ``marker_motion`` contains tracker errors, which should only change the arrows.

    Returns:
        RGBA image, see :func:`to_rgba`.
    """
    current = marker_motion[1:2] if dot_positions is None else dot_positions[None]  # (1, num_markers, 2)
    if tactile_rgb is None:
        image = to_rgba(render_markers(current, img_res)[0])
    else:
        image = to_rgba(overlay_markers(tactile_rgb[None], current, img_res)[0])
    if arrow_scale == 0:
        return image

    to_image = np.array([image.shape[1] / img_res[0], image.shape[0] / img_res[1]])
    initial, current = marker_motion.detach().cpu().numpy() * to_image
    for start, end in zip(initial, initial + arrow_scale * (current - initial)):
        if np.isfinite(start).all() and np.isfinite(end).all():
            start, end = (tuple(int(v) for v in point.round()) for point in (start, end))
            if start != end:
                cv2.arrowedLine(image, start, end, (255, 0, 0, 255), 1, cv2.LINE_AA, tipLength=0.2)
    return image


class DebugImageWindows:
    """UI windows which show an image per env, toggled by boolean attributes of the sensor prims.

    One instance per owner (sensor or simulator). Call :meth:`update` in the debug vis callback and :meth:`destroy`
    when the owner is invalidated.
    """

    def __init__(self):
        self._windows: dict[tuple[str, int], tuple] = {}

    def update(
        self,
        prim_view,
        name: str,
        get_image: Callable[[int], np.ndarray],
        attributes: tuple[str, ...] | None = None,
    ):
        """Creates, refreshes or closes the windows of one image.

        Args:
            prim_view: View of the sensor prims.
            name: Name of the image, used in the window title.
            get_image: Returns the RGBA image (see :func:`to_rgba`) of an env. Only called for enabled envs.
            attributes: Prim attributes which enable the window (any of them). Default: ``debug_<name>``.
        """
        attributes = attributes or (f"debug_{name}",)
        for env_id, prim in enumerate(prim_view.prims):
            key = (name, env_id)
            # an attribute only exists if its output was requested
            attrs = (prim.GetAttribute(attribute) for attribute in attributes)
            if not any(attr and attr.Get() for attr in attrs):
                self._close(key)
                continue
            image = get_image(env_id)
            height, width = image.shape[:2]
            if key not in self._windows:
                self._windows[key] = self._open(f"{prim_view.prim_paths[env_id]}/{name}", width, height)
            # the widget shows the new data of its provider, it does not have to be rebuilt
            self._windows[key][1].set_bytes_data(image.flatten().data, [width, height])

    def destroy(self):
        """Closes all windows."""
        for key in list(self._windows):
            self._close(key)

    @staticmethod
    def _open(title: str, width: int, height: int) -> tuple:
        import omni.ui  # only available with the Kit GUI

        scale = max(1.0, MIN_WINDOW_WIDTH / width)
        window = omni.ui.Window(title, width=int(width * scale), height=int(height * scale))
        provider = omni.ui.ByteImageProvider()
        with window.frame:
            omni.ui.ImageWithProvider(provider)
        return window, provider

    def _close(self, key: tuple[str, int]):
        if key in self._windows:
            window, provider = self._windows.pop(key)
            window.destroy()
            provider.destroy()
