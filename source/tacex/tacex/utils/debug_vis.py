"""Shared debug visualization of the GelSight sensor outputs."""

from __future__ import annotations

import numpy as np
import torch
from collections.abc import Callable

import cv2

import isaaclab.sim as sim_utils

from .markers import overlay_markers, render_markers

MIN_IMAGE_WIDTH = 320
"""Smaller images (e.g. a 32x24 height map) are shown with at least this width."""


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


class SensorDebugWindow:
    """Floating Kit window of one sensor, which shows the selected outputs of the selected env.

    The window has a field for the env and one checkbox per output. The selection is stored in boolean attributes of the
    sensor prims (``debug_<name>``), so setting them in code ticks the checkboxes, too.

    Call :meth:`update` for every output in the debug vis callback and :meth:`destroy` when the sensor is invalidated.
    Without the Kit GUI, nothing happens.
    """

    _num_opened = 0
    """Used to not open the windows on top of each other."""

    def __init__(self, title: str):
        self._title = title
        self._window = None
        self._entries: dict[str, dict] = {}
        self._env_id = 0
        self._prims = []

    def update(
        self,
        prim_view,
        name: str,
        get_image: Callable[[int], np.ndarray],
        attributes: tuple[str, ...] | None = None,
    ):
        """Adds the output to the window if it is new and refreshes its image if it is selected.

        Args:
            prim_view: View of the sensor prims.
            name: Name of the output, used as checkbox label.
            get_image: Returns the RGBA image (see :func:`to_rgba`) of an env. Only called if the output is selected.
            attributes: Prim attributes which select the output (any of them). Default: ``debug_<name>``.
        """
        if not sim_utils.SimulationContext.instance().has_gui:
            return
        attributes = attributes or (f"debug_{name}",)
        self._prims = prim_view.prims
        if self._window is None:
            self._open(attributes)
        # closed by the user
        if not self._window.visible:
            return
        if name not in self._entries:
            self._add_entry(name, attributes)

        entry = self._entries[name]
        enabled = self._is_enabled(entry, self._env_id)
        entry["model"].set_value(enabled)
        entry["image"].visible = enabled
        if not enabled:
            return
        image = get_image(self._env_id)
        height, width = image.shape[:2]
        entry["image"].height = self._ui.Pixel(height * max(1.0, MIN_IMAGE_WIDTH / width))
        # the widget shows the new data of its provider, it does not have to be rebuilt
        entry["provider"].set_bytes_data(image.flatten().data, [width, height])

    def destroy(self):
        """Closes the window."""
        if self._window is None:
            return
        for entry in self._entries.values():
            entry["provider"].destroy()
        self._entries.clear()
        self._window.destroy()
        self._window = None

    def _open(self, attributes: tuple[str, ...]):
        import omni.ui  # only available with the Kit GUI

        self._ui = omni.ui
        # start with an env for which the output was already enabled in code
        self._env_id = next(
            (i for i in range(len(self._prims)) if self._is_enabled({"attributes": attributes}, i)), 0
        )
        offset = 40 * SensorDebugWindow._num_opened
        SensorDebugWindow._num_opened += 1
        self._window = omni.ui.Window(
            self._title, width=MIN_IMAGE_WIDTH + 30, height=520, position_x=60 + offset, position_y=60 + offset
        )
        with self._window.frame:
            with omni.ui.VStack(spacing=4):
                with omni.ui.HStack(height=22, spacing=8):
                    omni.ui.Label("Env", width=30)
                    drag = omni.ui.IntDrag(min=0, max=max(len(self._prims) - 1, 0))
                    drag.model.set_value(self._env_id)
                    drag.model.add_value_changed_fn(lambda model: self._select_env(model.as_int))
                self._toggles = omni.ui.VStack(height=0, spacing=2)
                with omni.ui.ScrollingFrame():
                    self._images = omni.ui.VStack(height=0, spacing=4)

    def _add_entry(self, name: str, attributes: tuple[str, ...]):
        entry = {"attributes": attributes, "provider": self._ui.ByteImageProvider()}
        with self._toggles:
            with self._ui.HStack(height=20, spacing=8):
                entry["model"] = self._ui.CheckBox(width=20).model
                self._ui.Label(name)
        with self._images:
            entry["image"] = self._ui.ImageWithProvider(entry["provider"], visible=False)
        entry["model"].set_value(self._is_enabled(entry, self._env_id))
        entry["model"].add_value_changed_fn(lambda model: self._on_toggled(entry, model.as_bool))
        self._entries[name] = entry

    def _on_toggled(self, entry: dict, enabled: bool):
        # also called if the checkbox is only synchronized with the attributes
        if enabled != self._is_enabled(entry, self._env_id):
            self._set_enabled(entry, self._env_id, enabled)

    def _select_env(self, env_id: int):
        """Moves the selection of the outputs to another env."""
        env_id = min(max(env_id, 0), len(self._prims) - 1)
        if env_id == self._env_id:
            return
        # read all before writing: entries can share attributes
        enabled = [self._is_enabled(entry, self._env_id) for entry in self._entries.values()]
        for entry in self._entries.values():
            self._set_enabled(entry, self._env_id, False)
        for entry, value in zip(self._entries.values(), enabled):
            if value:
                self._set_enabled(entry, env_id, True)
        self._env_id = env_id

    def _is_enabled(self, entry: dict, env_id: int) -> bool:
        # an attribute only exists if its output was requested
        attrs = (self._prims[env_id].GetAttribute(attribute) for attribute in entry["attributes"])
        return any(attr and attr.Get() for attr in attrs)

    def _set_enabled(self, entry: dict, env_id: int, enabled: bool):
        for attribute in entry["attributes"]:
            attr = self._prims[env_id].GetAttribute(attribute)
            if attr:
                attr.Set(enabled)
