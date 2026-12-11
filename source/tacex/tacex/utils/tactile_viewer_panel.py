from __future__ import annotations

import math
import numpy as np
import torch

import cv2
import warp as wp

from ..tactile_output import TactileOutput


class TactileViewerPanel:
    """Shows the `tactile_rgb` output of GelSight sensors in the Newton GL viewer.

    The sidebar section "Tactile" selects the envs (e.g. "1, 3" or "0-3") and the sensors (e.g. left/right gripper finger). The selection is
    stored in the `debug_tactile_rgb` attributes of the sensor prims, so setting them in code or in the Kit GUI works too.
    The selected images are shown next to each other, ordered by sensor name. A yellow dot above the robot marks the
    selected envs. It only exists in the viewer, i.e. the sensor cameras do not see it.
    """

    def __init__(self, viewer):
        self.viewer = viewer
        self.sensors = {}
        self._env_text = ""
        self._editing_env_text = False
        viewer.register_ui_callback(self.draw_ui, position="panel")

    def update(self, sensor):
        """Has to be called by every sensor once per rendered frame."""
        # with the parent's name: sensors of different robots can have the same prim name
        name = "/".join(sensor.cfg.prim_path.split("/")[-2:])
        self.sensors[name] = sensor
        # the images of all sensors are logged together, so only one of them has to do it
        if name != min(self.sensors):
            return
        images = []
        for name, sensor in sorted(self.sensors.items()):
            env_ids = self._enabled_env_ids(sensor)
            if not env_ids:
                continue
            batch = sensor.data.output[TactileOutput.TACTILE_RGB][env_ids].cpu().numpy().copy()
            side = ""
            if len(self.sensors) > 1:
                # the part of the name which differs: the sensor (e.g. left/right) or else the robot
                part = 1 if len({n.split("/")[1] for n in self.sensors}) > 1 else 0
                side = f" {name.split('/')[part].rsplit('_', 1)[-1]}"
            for env_id, image in zip(env_ids, batch):
                self._draw_label(image, f"env {env_id}{side}")
            images.extend(batch)
        if images:
            # a batch of images is shown as a grid
            self.viewer.log_image("tactile_rgb", np.stack(images))
        self._mark_selected_envs()

    def _mark_selected_envs(self):
        # not a VisualizationMarkers instance, since those also show up in the camera images
        env_ids, positions = self._selected_positions()
        if not env_ids:
            self.viewer.log_points("/tacex/selected_envs", None, hidden=True)
            return
        positions = positions + torch.tensor([0.0, 0.0, 0.6])  # above the arm
        num_points = len(env_ids)
        self.viewer.log_points(
            "/tacex/selected_envs",
            wp.from_torch(positions, dtype=wp.vec3).to(self.viewer.device),
            radii=wp.full(num_points, 0.03, dtype=wp.float32, device=self.viewer.device),
            colors=wp.full(num_points, wp.vec3(1.0, 0.85, 0.0), dtype=wp.vec3, device=self.viewer.device),
        )

    def focus(self):
        """Moves the viewer camera to the (first) selected env."""
        env_ids, positions = self._selected_positions()
        if not env_ids:
            return
        # look from the front right and slightly from above at a point above the sensor, so that the dot is in view
        target = positions[0] + torch.tensor([0.0, 0.0, 0.2])
        offset = torch.tensor([1.3, 1.0, 0.5])
        direction = -offset / offset.norm()
        self.viewer.set_camera(
            wp.vec3(*(target + offset).tolist()),
            pitch=math.degrees(math.asin(direction[2].item())),
            yaw=math.degrees(math.atan2(direction[1].item(), direction[0].item())),
        )

    def _selected_positions(self) -> tuple[list[int], torch.Tensor | None]:
        """The selected envs and the positions of their (first) sensor, as drawn by the viewer."""
        for _, sensor in sorted(self.sensors.items()):
            env_ids = self._enabled_env_ids(sensor)
            if env_ids:
                break
        else:
            return [], None
        positions = sensor._prim_view.get_world_poses()[0]
        positions = getattr(positions, "torch", positions)
        if isinstance(positions, wp.array):
            positions = wp.to_torch(positions)
        positions = positions[env_ids].cpu().float()
        # the viewer can draw the envs with an additional offset
        offsets = getattr(self.viewer, "world_offsets", None)
        if offsets is not None:
            positions += wp.to_torch(offsets)[env_ids].cpu()
        return env_ids, positions

    def draw_ui(self, imgui):
        if not self.sensors or not imgui.collapsing_header("Tactile"):
            return
        enabled = {name: self._enabled_env_ids(sensor) for name, sensor in sorted(self.sensors.items())}
        selected = [name for name, env_ids in enabled.items() if env_ids]
        env_ids = sorted({env_id for ids in enabled.values() for env_id in ids})
        num_envs = min(len(sensor._prim_view.prims) for sensor in self.sensors.values())

        # while the user types, don't overwrite the text
        if not self._editing_env_text:
            self._env_text = ", ".join(map(str, env_ids))
        _, self._env_text = imgui.input_text("Envs", self._env_text)
        self._editing_env_text = imgui.is_item_active()
        # apply with Enter or by clicking somewhere else
        changed = imgui.is_item_deactivated_after_edit()
        if changed:
            env_ids = self._parse_env_ids(self._env_text, num_envs) or env_ids

        if len(self.sensors) > 1:
            for name in enabled:
                toggled, checked = imgui.checkbox(name, name in selected)
                # keep at least one sensor selected
                if toggled and (checked or len(selected) > 1):
                    selected = [*selected, name] if checked else [n for n in selected if n != name]
                    changed = True

        focus = imgui.button("Focus camera")
        image_logger = getattr(self.viewer, "_image_logger", None)
        if image_logger is not None:
            toggled, show = imgui.checkbox("Show image window", image_logger._selected == "tactile_rgb")
            if toggled:
                image_logger._selected = "tactile_rgb" if show else None

        if changed:
            # nothing enabled yet: show all sensors
            selected = selected or list(self.sensors)
            for name, sensor in self.sensors.items():
                for i, prim in enumerate(sensor._prim_view.prims):
                    prim.GetAttribute("debug_tactile_rgb").Set(name in selected and i in env_ids)

        if focus:
            self.focus()

    @staticmethod
    def _parse_env_ids(text: str, num_envs: int) -> list[int]:
        """Parses e.g. "1, 3" or "0-3". Invalid entries and envs which don't exist are ignored."""
        env_ids = set()
        for part in text.replace(" ", "").split(","):
            first, _, last = part.partition("-")
            if first.isdigit() and (last or first).isdigit():
                env_ids.update(range(int(first), min(int(last or first), num_envs - 1) + 1))
        return sorted(env_ids)

    @staticmethod
    def _draw_label(image: np.ndarray, text: str):
        white = 255 if image.dtype == np.uint8 else 1.0
        for color, thickness in (((0, 0, 0), 4), ((white, white, white), 1)):
            cv2.putText(image, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _enabled_env_ids(sensor) -> list[int]:
        return [i for i, prim in enumerate(sensor._prim_view.prims) if prim.GetAttribute("debug_tactile_rgb").Get()]
