"""TacSL simulation approach: wraps Isaac Lab's TacSL visuo-tactile sensor for TacEx.

Two kinds of outputs, each enabled by the GelSight sensor's cfg slots and data types:

- optical (``"tactile_rgb"``): Isaac Lab's ``GelsightRender`` (Taxim-style polynomial lookup) applied to the sensor's
  height map. TacSL itself renders the difference between a "nominal" (no-contact) depth image and the current one;
  TacEx's height map already is that difference (0 = undeformed gelpad, negative = pressed in), so no nominal
  render is needed. Note: Looks more like that Tacto than Taxim, because no Gaussian Kernel blur.
- force field (``"force_field"``): Isaac Lab's SDF-based penalty forces at a grid of points on the gelpad surface.
  The Isaac Lab code is reused through ``_TacSLForceField``, a ``VisuoTactileSensor`` subclass that is not
  registered as a sensor (no callbacks, no camera); only the tactile point generation is replaced to support
  TacEx gelpad assets. ``"marker_force"`` averages these forces
  around the gelpad markers, ``"force_field_image"`` draws either as arrows.
"""

from __future__ import annotations

import itertools
import logging
import numpy as np
import re
import torch
import trimesh
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import cv2
import torchvision.transforms.functional as F
import warp as wp
from isaaclab_contrib.sensors.tacsl_sensor import VisuoTactileSensor, VisuoTactileSensorData
from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_render import GelsightRender
from pxr import Gf, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils

from ...tactile_output import TactileOutput
from ...utils.debug_vis import to_rgba
from ..gelsight_simulator import GelSightSimulator
from .force_field_image import draw_force_field, draw_marker_force

if TYPE_CHECKING:
    from ...gelsight_sensor import GelSightSensor
    from .tacsl_sim_cfg import TacSLForceFieldCfg, TacSLSimulatorCfg

logger = logging.getLogger(__name__)


class TacSLSimulator(GelSightSimulator):
    """TacSL optical and force field simulation for GelSight sensors (see module docstring)."""

    cfg: TacSLSimulatorCfg

    def __init__(self, sensor: GelSightSensor, cfg: TacSLSimulatorCfg):
        super().__init__(sensor=sensor, cfg=cfg)

        self._renderer: GelsightRender | None = None
        self._render_res: tuple[int, int] | None = None  # (width, height) of the calibration
        self._rest_img: torch.Tensor | None = None  # no-contact tactile image (height, width, 3)

        self._force_field: _TacSLForceField | None = None
        self._rest_force_image: torch.Tensor | None = None  # force field image without contact
        self._marker_pos: torch.Tensor | None = None  # (M, 2) marker pixels (x, y), None without markers
        self._marker_img_res: tuple[int, int] | None = None  # (width, height) the marker pixels refer to
        self._marker_weights: torch.Tensor | None = None  # (M, P) averages the tactile points around each marker
        self._shear_to_camera: torch.Tensor | None = None  # (2, 2) tactile frame shear -> camera image (x, y)

    """
    Which outputs this instance provides (decided by the sensor's cfg slots and data types).
    """

    @property
    def optical_enabled(self) -> bool:
        return self.sensor.optical_simulator is self and TactileOutput.TACTILE_RGB in self.sensor.cfg.data_types

    @property
    def force_field_enabled(self) -> bool:
        requested = {TactileOutput.FORCE_FIELD, TactileOutput.FORCE_FIELD_IMAGE, TactileOutput.MARKER_FORCE} & set(
            self.sensor.cfg.data_types
        )
        return self.sensor.force_field_simulator is self and bool(requested)

    """
    Initialization.
    """

    def _initialize_impl(self):
        self._device = self.sensor._device if self.cfg.device is None else self.cfg.device
        self._num_envs = self.sensor._num_envs

        if self.optical_enabled:
            self._initialize_optical()
        if self.force_field_enabled:
            self._initialize_force_field()

    def _initialize_optical(self):
        render_cfg = self.cfg.render_cfg
        self._render_res = (render_cfg.image_width, render_cfg.image_height)

        if self.cfg.mm_per_pixel_from_sensor:
            cam_cfg = self.sensor.cfg.sensor_camera_cfg
            mm_per_px_w = cam_cfg.view_width_m * 1000 / render_cfg.image_width
            mm_per_px_h = cam_cfg.view_height_m * 1000 / render_cfg.image_height
            if abs(mm_per_px_w / mm_per_px_h - 1.0) > 0.01:
                logger.warning(
                    f"TacSL calibration resolution {render_cfg.image_width}x{render_cfg.image_height} does not have"
                    f" the aspect ratio of the sensor view ({cam_cfg.view_width_m * 1000:.2f} x"
                    f" {cam_cfg.view_height_m * 1000:.2f} mm); using the width scale {mm_per_px_w:.4f} mm/px."
                )
            if abs(mm_per_px_w / render_cfg.mm_per_pixel - 1.0) > 0.1:
                logger.warning(
                    f"TacSL render scale from the sensor view ({mm_per_px_w:.4f} mm/px) differs by more than 10% from"
                    f" the calibration's mm_per_pixel ({render_cfg.mm_per_pixel:.4f})."
                )
            render_cfg = render_cfg.replace(mm_per_pixel=mm_per_px_w)

        self._renderer = GelsightRender(render_cfg, device=self._device)

        if self.cfg.background_override_path is not None:
            background = _load_background(self.cfg.background_override_path)
            if background.shape != (render_cfg.image_height, render_cfg.image_width, 3):
                raise ValueError(
                    f"Background {self.cfg.background_override_path} has shape {background.shape}, expected the"
                    f" calibration resolution ({render_cfg.image_height}, {render_cfg.image_width}, 3)."
                )
            self._renderer.background_tensor = torch.tensor(background, device=self._device)

        # no-contact image (written into the output by reset): the rendering of an undeformed gel, i.e. a zero height
        # map at the camera resolution (rendering is independent per env, so one env suffices)
        cam_h, cam_w = self.sensor._data.output[TactileOutput.HEIGHT_MAP].shape[1:]
        self._rest_img = self._render(torch.zeros((1, cam_h, cam_w), device=self.sensor._device))[0]

    def _initialize_force_field(self):
        ff_cfg = self.cfg.force_field
        if ff_cfg.elastomer_prim_path_expr is None:
            raise ValueError(
                "TacSL force field: set force_field.elastomer_prim_path_expr (the gelpad rigid body) to use the"
                " 'force_field' output."
            )
        elastomer_expr = self._resolve_env_regex_ns(ff_cfg.elastomer_prim_path_expr)
        contact_expr = self._resolve_env_regex_ns(ff_cfg.contact_object_prim_path_expr)

        elastomer_prims = sim_utils.find_matching_prims(elastomer_expr)
        if len(elastomer_prims) != self._num_envs:
            raise RuntimeError(
                f"TacSL force field: found {len(elastomer_prims)} elastomer prims for '{elastomer_expr}', expected"
                f" {self._num_envs} (one per env)."
            )
        if not elastomer_prims[0].HasAPI(UsdPhysics.RigidBodyAPI):
            raise RuntimeError(
                f"TacSL force field: elastomer prim '{elastomer_prims[0].GetPath()}' must be a rigid body, since"
                " its pose and velocity are read from the physics simulation."
            )

        self._force_field = _TacSLForceField(
            cfg=ff_cfg.replace(elastomer_prim_path_expr=elastomer_expr, contact_object_prim_path_expr=contact_expr),
            elastomer_prim=elastomer_prims[0],
            num_envs=self._num_envs,
            device=self._device,
            physics_sim_view=sim_utils.SimulationContext.instance().physics_manager.get_physics_sim_view(),
        )
        self._force_field._initialize_force_field()
        self._initialize_image_orientation(elastomer_prims[0])

        markers = self.sensor.cfg.marker_cfg.get_positions()
        if markers is not None:
            self._initialize_markers(elastomer_prims[0], *markers)
        elif TactileOutput.MARKER_FORCE in self.sensor.cfg.data_types:
            raise ValueError("TacSL force field: set marker_cfg.positions in the sensor cfg to use 'marker_force'.")

        num_pts = self._force_field.num_tactile_points
        zeros = torch.zeros((1, num_pts), device=self._device)
        self._rest_force_image = self._render_force_images(zeros, zeros[..., None].expand(-1, -1, 2))[0]

    def _camera_in_body(self, elastomer_prim) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Image right, image down, view direction and position of the sensor camera in the elastomer body frame (from
        the poses authored in USD, the camera is rigidly mounted to the gelpad)."""
        camera_expr = f"{self.sensor.cfg.prim_path}/{self.sensor.cfg.sensor_camera_cfg.prim_name}"
        camera_prim = sim_utils.find_first_matching_prim(camera_expr)
        if camera_prim is None:
            raise RuntimeError(f"TacSL force field: no sensor camera found at '{camera_expr}'.")
        cache = UsdGeom.XformCache()
        body_tf = Gf.Transform(cache.GetLocalToWorldTransform(elastomer_prim))
        body_pose = Gf.Matrix4d().SetRotate(body_tf.GetRotation()).SetTranslateOnly(body_tf.GetTranslation())
        # row-vector convention: rows 0-2 are the camera axes (OpenGL: x right, y up, -z view), row 3 its position
        cam_in_body = cache.GetLocalToWorldTransform(camera_prim) * body_pose.GetInverse()
        cam_in_body = torch.tensor(np.array(cam_in_body), dtype=torch.float32, device=self._device)
        axes = torch.nn.functional.normalize(cam_in_body[:3, :3], dim=-1)
        return axes[0], -axes[1], -axes[2], cam_in_body[3, :3]

    def _initialize_image_orientation(self, elastomer_prim):
        """Orients the force field image like the camera image: which tactile point is drawn where, and the shear
        directions. Only turns and mirrors the grid (nearest multiple of 90 deg)."""
        rows, cols = self.cfg.force_field.tactile_array_size
        right, down, _, _ = self._camera_in_body(elastomer_prim)
        # image (down, right) in terms of the (rows, cols) grid axes
        grid_to_image = torch.stack([down, right])[:, self._force_field.grid_axes]
        point_ids = torch.arange(rows * cols, device=self._device).view(rows, cols)
        if grid_to_image[0, 1].abs() > grid_to_image[0, 0].abs():
            point_ids = point_ids.T
            grid_to_image = grid_to_image * (1.0 - torch.eye(2, device=self._device))
        else:
            grid_to_image = grid_to_image * torch.eye(2, device=self._device)
        grid_to_image = grid_to_image.sign()
        flips = [dim for dim in (0, 1) if grid_to_image[dim].sum() < 0]
        self._image_point_ids = point_ids.flip(flips)
        self._shear_to_image = grid_to_image @ self._force_field.shear_to_grid

    def _initialize_markers(self, elastomer_prim, positions: np.ndarray, img_res: tuple[int, int]):
        """Projects the tactile points into the sensor camera (from the poses authored in USD, the camera is rigidly
        mounted to the gelpad) and sets up the averaging around the markers."""
        ff_cfg = self.cfg.force_field
        cam_cfg = self.sensor.cfg.sensor_camera_cfg
        right, down, view, cam_pos = self._camera_in_body(elastomer_prim)

        rel = self._force_field._tactile_pos_local - cam_pos
        distance = rel @ view
        if (distance <= 0).any():
            raise RuntimeError("TacSL marker force: tactile points lie behind the sensor camera.")
        self._marker_img_res = img_res
        width, height = img_res
        # pinhole camera which sees view_width_m x view_height_m at the gel surface
        gel_distance = self.sensor.cfg.get_gel_surface_to_camera_distance_m()
        focal = (
            torch.tensor([width / cam_cfg.view_width_m, height / cam_cfg.view_height_m], device=self._device)
            * gel_distance
        )
        center = torch.tensor([width / 2, height / 2], device=self._device)
        self._point_pixels = center + torch.stack([rel @ right, rel @ down], dim=-1) / distance[:, None] * focal

        self._marker_pos = torch.tensor(positions, dtype=torch.float32, device=self._device)
        mm_per_px = torch.tensor(
            [cam_cfg.view_width_m * 1000 / width, cam_cfg.view_height_m * 1000 / height], device=self._device
        )
        near = torch.cdist(self._marker_pos * mm_per_px, self._point_pixels * mm_per_px) <= ff_cfg.marker_pool_radius_mm
        count = near.sum(dim=1, keepdim=True)
        self._marker_weights = near / count.clamp(min=1)
        if (count == 0).any():
            logger.warning(
                f"TacSL marker force: {int((count == 0).sum())} of {len(self._marker_pos)} markers have no tactile"
                " point within marker_pool_radius_mm, their force stays zero."
            )

        # tactile frame -> elastomer body frame -> camera image axes
        quat = self._force_field._tactile_quat_local[:1]
        basis = torch.eye(3, device=self._device)[:2]
        tactile_xy = math_utils.quat_apply(quat.expand(2, 4), basis)  # (2, 3) tactile x, y in the body frame
        self._shear_to_camera = torch.stack([right, down]) @ tactile_xy.T

    def compute_marker_force(self, normal_force: torch.Tensor, shear_force: torch.Tensor) -> torch.Tensor:
        """Marker forces (B, M, 3) from the tactile point forces (B, P) and (B, P, 2) of the force field.

        Per marker: the mean over the tactile points around it, as shear x (right) and y (down) in the camera image in
        units of ``marker_shear_force_scale``, and the normal force magnitude in units of ``marker_normal_force_max``,
        clipped to [0, 1].
        """
        ff_cfg = self.cfg.force_field
        shear = self._marker_weights @ (shear_force @ self._shear_to_camera.T) / ff_cfg.marker_shear_force_scale
        normal = normal_force.abs() @ self._marker_weights.T / ff_cfg.marker_normal_force_max
        return torch.cat([shear, normal.clamp(max=1.0)[..., None]], dim=-1)

    def get_output_shape(self, data_type: str) -> tuple[int, ...] | dict[str, tuple[int, ...]]:
        if data_type == TactileOutput.TACTILE_RGB:
            w, h = self.cfg.tactile_img_res
            return (h, w, 3)
        if data_type == TactileOutput.MARKER_FORCE:
            return (len(self._marker_pos), 3)
        if data_type == TactileOutput.FORCE_FIELD_IMAGE:
            return tuple(self._rest_force_image.shape)
        if data_type == TactileOutput.FORCE_FIELD:
            num_pts = self._force_field.num_tactile_points
            return {
                "points_pos_w": (num_pts, 3),
                "penetration_depth": (num_pts,),
                "normal_force": (num_pts,),
                "shear_force": (num_pts, 2),
            }
        return super().get_output_shape(data_type)

    def _resolve_env_regex_ns(self, expr: str | None) -> str | None:
        """Replaces ``{ENV_REGEX_NS}`` (not resolved by the scene inside simulator cfgs) using the sensor prim path."""
        if expr is None or "{ENV_REGEX_NS}" not in expr:
            return expr
        # the env wildcard is 'env_.*' or, in paths filled in by the InteractiveScene, 'env_[^/]+'
        match = re.match(r"^(.*?/env_(?:\.\*|\[\^/\]\+))", self.sensor.cfg.prim_path)
        if match is None:
            raise ValueError(
                f"Cannot resolve '{{ENV_REGEX_NS}}' in '{expr}': the sensor prim path '{self.sensor.cfg.prim_path}'"
                " contains no 'env_[^/]+' or 'env_.*'. Use the full prim path expression instead."
            )
        return expr.format(ENV_REGEX_NS=match.group(1))

    """
    Simulation.
    """

    def optical_simulation(self):
        """Renders the tactile RGB images into the sensor's ``tactile_rgb`` buffer (num_envs, height, width, 3),
        values in [0, 1]."""
        out = self._output_buffers[TactileOutput.TACTILE_RGB]
        out[:] = self._render(self.sensor._data.output[TactileOutput.HEIGHT_MAP]).to(out.device)

    def _render(self, height_map: torch.Tensor) -> torch.Tensor:
        """Tactile images (N, height, width, 3) in [0, 1] for height maps (N, H, W) in mm (0 = undeformed, < 0 =
        pressed in)."""
        render_w, render_h = self._render_res
        if tuple(height_map.shape[1:]) != (render_h, render_w):
            height_map = F.resize(height_map, [render_h, render_w])

        # TacSL renders "nominal depth - current depth" in meters, i.e. how far the gelpad is pushed in
        press_depth_m = torch.clamp(-height_map, min=0.0).to(self._device) / 1000.0
        img = self._renderer.render(press_depth_m).float() / 255.0  # (N, H, W, 3)

        w, h = self.cfg.tactile_img_res
        if (render_w, render_h) != (w, h):
            img = F.resize(img.permute(0, 3, 1, 2), [h, w]).permute(0, 2, 3, 1)
        return img

    def force_field_simulation(self):
        """Simulates the force field into the sensor's requested buffers (updated in place).

        ``force_field`` (dict of tensors): ``points_pos_w`` (N, P, 3) tactile point positions in the world frame [m];
        ``penetration_depth`` (N, P) [m]; ``normal_force`` (N, P) and ``shear_force`` (N, P, 2) in the tactile frame
        (z = contact normal), in the units of the penalty stiffnesses.

        ``marker_force`` (N, M, 3): see :meth:`compute_marker_force`.

        ``force_field_image`` (N, height, width, 3) in [0, 1]: see :meth:`_render_force_images`.
        """
        ff = self._force_field
        ff._update_force_field(slice(None))
        if TactileOutput.FORCE_FIELD in self._output_buffers:
            out = self._output_buffers[TactileOutput.FORCE_FIELD]
            out["points_pos_w"][:] = ff._data.tactile_points_pos_w
            out["penetration_depth"][:] = ff._data.penetration_depth
            out["normal_force"][:] = ff._data.tactile_normal_force
            out["shear_force"][:] = ff._data.tactile_shear_force
        if TactileOutput.MARKER_FORCE in self._output_buffers:
            out = self._output_buffers[TactileOutput.MARKER_FORCE]
            out[:] = self.compute_marker_force(ff._data.tactile_normal_force, ff._data.tactile_shear_force).to(
                out.device
            )
        if TactileOutput.FORCE_FIELD_IMAGE in self._output_buffers:
            out = self._output_buffers[TactileOutput.FORCE_FIELD_IMAGE]
            images = self._render_force_images(ff._data.tactile_normal_force, ff._data.tactile_shear_force)
            out[:] = images.to(out.device)

    def _render_force_images(self, normal_force: torch.Tensor, shear_force: torch.Tensor) -> torch.Tensor:
        """RGB images (B, H, W, 3) in [0, 1] of the forces (B, P) and (B, P, 2).

        With markers (sensor cfg ``marker_cfg.positions``): one arrow per marker showing :meth:`compute_marker_force`, of size
        (B, marker image height, width, 3).

        Else one arrow per tactile point, laid out like the camera image: (H, W) is ``vis_cell_size`` times
        ``force_field.tactile_array_size``, swapped if its first axis is horizontal in the camera image. The arrow is the
        shear force, in camera image directions; its color goes from green (no normal force) to red (``vis_normal_force_max``).
        """
        ff_cfg = self.cfg.force_field
        if self._marker_pos is not None:
            return self._draw_markers(self.compute_marker_force(normal_force, shear_force))
        point_ids = self._image_point_ids
        # tactile frame -> image directions (down, right)
        shear = (shear_force @ self._shear_to_image.T)[:, point_ids]
        return draw_force_field(
            # the normal force is negative (it points into the gelpad), the color uses its magnitude
            (normal_force.abs() / ff_cfg.vis_normal_force_max).clamp(max=1.0)[:, point_ids],
            shear / ff_cfg.vis_shear_force_per_cell,
            cell_size=ff_cfg.vis_cell_size,
            max_arrow_cells=ff_cfg.vis_max_arrow_cells,
        )

    def _draw_markers(self, marker_force: torch.Tensor) -> torch.Tensor:
        ff_cfg = self.cfg.force_field
        return draw_marker_force(
            marker_force,
            self._marker_pos,
            self._marker_img_res,
            arrow_px=ff_cfg.vis_marker_arrow_px,
            max_arrow=ff_cfg.vis_max_arrow_cells,
        )

    def no_contact_images(self) -> tuple[torch.Tensor, torch.Tensor]:
        index = torch.zeros(self.sensor._num_envs, dtype=torch.long, device=self._rest_img.device)
        return self._rest_img[None], index

    def compute_indentation_depth(self) -> torch.Tensor:
        """Deepest point of the height map (mm), same as the sensor's default."""
        return -self.sensor._data.output[TactileOutput.HEIGHT_MAP].amin((1, 2))

    def reset(self, env_ids: Sequence[int] | None = None):
        """Stateless: writes the no-contact state into the env_ids rows of the outputs (tactile image of the undeformed
        gel, zero forces; the tactile point positions are recomputed on the next update)."""
        idx = slice(None) if env_ids is None else env_ids
        if TactileOutput.TACTILE_RGB in self._output_buffers:
            out = self._output_buffers[TactileOutput.TACTILE_RGB]
            out[idx] = self._rest_img.to(out.device)
        if TactileOutput.FORCE_FIELD_IMAGE in self._output_buffers:
            out = self._output_buffers[TactileOutput.FORCE_FIELD_IMAGE]
            out[idx] = self._rest_force_image.to(out.device)
        if TactileOutput.MARKER_FORCE in self._output_buffers:
            self._output_buffers[TactileOutput.MARKER_FORCE][idx] = 0.0
        if TactileOutput.FORCE_FIELD in self._output_buffers:
            for key in ("penetration_depth", "normal_force", "shear_force"):
                self._output_buffers[TactileOutput.FORCE_FIELD][key][idx] = 0.0

    """
    Debug visualization.
    """

    def _set_debug_vis_impl(self, debug_vis: bool):
        super()._set_debug_vis_impl(debug_vis)
        if self._force_field is not None:
            self._force_field._set_debug_vis_impl(debug_vis)

    def _debug_vis_callback(self, event):
        if self._force_field is not None:
            self._force_field._debug_vis_callback(event)
        if self.sensor.prim_view is None:
            return
        if self.optical_enabled:
            self._update_debug_windows((TactileOutput.TACTILE_RGB,), "tacsl_rgb", self._get_tactile_rgb_image)
        if self.force_field_enabled:
            self._update_debug_windows(
                (TactileOutput.FORCE_FIELD, TactileOutput.FORCE_FIELD_IMAGE, TactileOutput.MARKER_FORCE),
                "tacsl_force_field",
                self._get_force_field_debug_image,
            )

    def _get_tactile_rgb_image(self, env_id: int) -> np.ndarray:
        return _to_uint8(self.sensor._data.output[TactileOutput.TACTILE_RGB][env_id])

    def _get_force_field_debug_image(self, env_id: int) -> np.ndarray:
        if TactileOutput.FORCE_FIELD_IMAGE in self._output_buffers:
            return _to_uint8(self._output_buffers[TactileOutput.FORCE_FIELD_IMAGE][env_id])
        env = [env_id]
        if TactileOutput.MARKER_FORCE in self._output_buffers:
            return _to_uint8(
                self._draw_markers(self._output_buffers[TactileOutput.MARKER_FORCE][env].to(self._device))[0]
            )
        out = self._output_buffers[TactileOutput.FORCE_FIELD]
        images = self._render_force_images(
            out["normal_force"][env].to(self._device), out["shear_force"][env].to(self._device)
        )
        return _to_uint8(images[0])

    def _update_debug_windows(self, data_types: tuple[str, ...], title: str, get_image: Callable[[int], np.ndarray]):
        """Shows ``get_image(i)`` (RGB uint8) for every sensor with a USD attribute ``debug_<data_type>`` turned on."""
        self.sensor._debug_window.update(
            self.sensor.prim_view,
            title,
            lambda i: to_rgba(get_image(i), (0, 255)),
            tuple(f"debug_{data_type}" for data_type in data_types),
        )


class _TacSLForceField(VisuoTactileSensor):
    """Isaac Lab's TacSL force field code, used without the sensor machinery.

    ``VisuoTactileSensor.__init__`` is deliberately not called: this object is not a sensor (no SensorBase callbacks,
    no camera). It only provides the attributes the reused methods read (see ``VisuoTactileSensor.__init__``):
    ``_initialize_force_field``, ``_create_physx_views``, ``_update_force_field`` and the force computation, as well as
    the tactile point markers. ``_generate_tactile_points`` is replaced (see there), and the contact object's SDF view
    is wrapped (see :class:`_BodyFrameSdfView`).
    """

    def __init__(
        self, cfg: TacSLForceFieldCfg, elastomer_prim, num_envs: int, device: str, physics_sim_view
    ):  # noqa: D107
        self.cfg = cfg
        self._data = VisuoTactileSensorData()
        self._device = device
        self._num_envs = num_envs
        self._parent_prims = [elastomer_prim]  # TacSL's elastomer is the parent prim of its sensor prim
        self._physics_sim_view = physics_sim_view

        self._tactile_pos_local = None
        self._tactile_quat_local = None
        self._elastomer_com_b = None
        self._contact_object_com_b = None
        self._elastomer_body_view = None
        self._contact_object_body_view = None
        self._contact_object_sdf_view = None
        self._tactile_visualizer = None
        # TacSL's debug visualization checks it to update the buffers itself, which the GelSight sensor does here
        self._is_initialized = False
        self.num_tactile_points = 0
        self.grid_axes = None  # body frame axes of the grid's (rows, cols)
        self.shear_to_grid = None  # (2, 2): shear in the tactile frame -> along the (rows, cols) grid axes

    def __del__(self):
        pass  # not registered as a sensor, nothing to unsubscribe

    def _create_physx_views(self) -> None:
        """TacSL's views, with the contact object's SDF queried in its rigid body frame."""
        # TacSL takes the elastomer body to be the parent of its sensor prim
        self.cfg.prim_path = f"{self.cfg.elastomer_prim_path_expr}/tactile_sensor"
        super()._create_physx_views()
        if self.cfg.contact_object_prim_path_expr is None:
            return
        mesh_prim, body_prim = self._find_contact_object_components()
        # the same mesh and body in every env, in env order (like the views)
        mesh_path = mesh_prim.GetPath().pathString.replace("env_0", "env_[^/]+")
        body_path = body_prim.GetPath().pathString.replace("env_0", "env_[^/]+")
        meshes = sim_utils.find_matching_prims(mesh_path)
        bodies = sim_utils.find_matching_prims(body_path)
        if len(meshes) != self._num_envs or len(bodies) != self._num_envs:
            raise RuntimeError(
                f"TacSL force field: found {len(meshes)} contact meshes for '{mesh_path}' and {len(bodies)} bodies for"
                f" '{body_path}', expected {self._num_envs} of each (one per env)."
            )
        mesh_to_body = np.stack(
            [_mesh_to_body_transform(mesh, body) for mesh, body in zip(meshes, bodies, strict=True)]
        )
        mesh_to_body = torch.tensor(mesh_to_body, dtype=torch.float32, device=self._device)
        # row-vector convention -> p_body = linear @ p_mesh + translation
        self._contact_object_sdf_view = _BodyFrameSdfView(
            self._contact_object_sdf_view,
            linear=mesh_to_body[:, :3, :3].transpose(1, 2),
            translation=mesh_to_body[:, 3, :3],
        )

    def _generate_tactile_points(self, num_divs: list, margin: float, visualize: bool):
        """Generates the tactile point grid on the gelpad surface (in the elastomer body frame).

        Same ray-casting scheme as TacSL, extended for TacEx gelpad assets:

        - uses the first visual mesh below the elastomer, else any mesh (TacEx gelpads may only have a collision mesh)
        - triangulates polygon faces and applies the mesh's transform relative to the elastomer body
        - contact side from ``cfg.contact_normal_local`` (TacSL's dome heuristic fails for flat gelpads)
        - tactile frame z = outward contact normal for any gelpad orientation (TacSL assumes the normal along z)
        """
        elastomer_prim = self._parent_prims[0]
        mesh_prim = sim_utils.get_first_matching_child_prim(
            elastomer_prim.GetPath(), predicate=lambda p: p.IsA(UsdGeom.Mesh) and not p.HasAPI(UsdPhysics.CollisionAPI)
        ) or sim_utils.get_first_matching_child_prim(elastomer_prim.GetPath(), predicate=lambda p: p.IsA(UsdGeom.Mesh))
        if mesh_prim is None:
            raise RuntimeError(f"TacSL force field: no mesh found below elastomer '{elastomer_prim.GetPath()}'.")

        points, faces = _mesh_in_body_frame(mesh_prim, elastomer_prim)
        mesh = trimesh.Trimesh(vertices=points, faces=faces, process=False)

        bounds = np.array([points.min(axis=0), points.max(axis=0)])
        dims = bounds[1] - bounds[0]
        slim_axis = int(np.argmin(dims))
        center = bounds.mean(axis=0)

        if self.cfg.contact_normal_local is not None:
            normal = np.asarray(self.cfg.contact_normal_local, dtype=float)
            normal /= np.linalg.norm(normal)
            if abs(normal[slim_axis]) < 0.99:
                raise ValueError(
                    f"contact_normal_local {tuple(self.cfg.contact_normal_local)} is not parallel to the gelpad's"
                    f" thinnest axis ({'xyz'[slim_axis]}) in the elastomer frame."
                )
            tip_sign = float(np.sign(normal[slim_axis]))
        else:
            offset = mesh.center_mass[slim_axis] - center[slim_axis]
            if abs(offset) < 1e-3 * dims[slim_axis]:
                raise ValueError(
                    f"Cannot detect the contact side of the flat gelpad '{mesh_prim.GetPath()}'. Set"
                    " force_field.contact_normal_local (outward normal in the elastomer frame)."
                )
            tip_sign = 1.0 if offset > 0 else -1.0

        # grid on the plane, rays cast from outside the contact side toward the gelpad (as in TacSL)
        axes = [a for a in range(3) if a != slim_axis]
        spacing = min((dims[axes] - 2.0 * margin) / (np.array(num_divs) + 1))
        grid_axes = []
        for axis_i in range(3):
            if axis_i == slim_axis:
                grid_axes.append([center[slim_axis] + tip_sign * (dims[slim_axis] + 1.0)])
            else:
                n = num_divs[axes.index(axis_i)]
                ticks = np.linspace(
                    center[axis_i] - spacing * (n + 1) / 2.0, center[axis_i] + spacing * (n + 1) / 2.0, n + 2
                )
                grid_axes.append(ticks[1:-1])
        origins = np.array(list(itertools.product(*grid_axes)))
        ray_dir = np.zeros(3)
        ray_dir[slim_axis] = -tip_sign
        _, index_ray, locations = trimesh.ray.ray_triangle.RayMeshIntersector(mesh).intersects_id(
            origins, np.tile(ray_dir, (len(origins), 1)), return_locations=True, multiple_hits=False
        )
        if visualize:
            trimesh.Scene([mesh, trimesh.PointCloud(locations, colors=(0.0, 0.0, 1.0))]).show()

        tactile_points = locations[index_ray.argsort()]
        self._tactile_pos_local = torch.tensor(tactile_points, dtype=torch.float32, device=self._device)
        self.num_tactile_points = len(tactile_points)
        if self.num_tactile_points != num_divs[0] * num_divs[1]:
            raise RuntimeError(
                f"TacSL force field: {self.num_tactile_points} of {num_divs[0] * num_divs[1]} tactile points hit the"
                f" gelpad mesh '{mesh_prim.GetPath()}'. Increase tactile_margin or check contact_normal_local."
            )

        # tactile frame: z = outward normal; x, y chosen so that a z-normal gelpad gets TacSL's frame (Rz(-pi))
        a, b = (slim_axis + 1) % 3, (slim_axis + 2) % 3
        rot = np.zeros((3, 3))
        rot[a, 0] = -1.0  # x = -e_a
        rot[b, 1] = -tip_sign  # y = -sign * e_b  (keeps the frame right-handed)
        rot[slim_axis, 2] = tip_sign  # z = sign * e_slim
        self.grid_axes = axes
        self.shear_to_grid = torch.tensor(rot[axes, :2], dtype=torch.float32, device=self._device)
        quat = math_utils.quat_from_matrix(torch.tensor(rot, dtype=torch.float32, device=self._device))
        self._tactile_quat_local = quat.unsqueeze(0).repeat(self.num_tactile_points, 1)

        logger.info(f"TacSL force field: {self.num_tactile_points} tactile points on '{mesh_prim.GetPath()}'.")


class _BodyFrameSdfView:
    """PhysX SDF view queried with points in the rigid body frame.

    The PhysX view expects points in the frame of the collision mesh, in its unscaled units, and returns distances in
    these units. TacSL passes points in the body frame (m), which is only the same if the mesh has no scale, offset or
    rotation relative to its body. Distances are exact for a uniform scale, and a first order approximation (from the
    surface normal) for a non-uniform one.
    """

    def __init__(self, view, linear: torch.Tensor, translation: torch.Tensor):
        """``p_body = linear @ p_mesh + translation``, per env: (N, 3, 3) and (N, 3)."""
        self._view = view
        self._inverse = torch.linalg.inv(linear)
        self._translation = translation
        self._mean_scale = torch.linalg.det(linear).abs() ** (1.0 / 3.0)

    def get_sdf_and_gradients(self, points: wp.array) -> wp.array:
        """(N, P, 4) for points (N, P, 3) in the body frame: unit gradient in the body frame and signed distance (m)."""
        points_mesh = (wp.to_torch(points) - self._translation[:, None, :]) @ self._inverse.transpose(1, 2)
        result = wp.to_torch(self._view.get_sdf_and_gradients(wp.from_torch(points_mesh)))
        # normals transform with the inverse transpose; its length converts the distance
        normal = torch.nn.functional.normalize(result[..., :3], dim=-1) @ self._inverse
        length = torch.linalg.vector_norm(normal, dim=-1)
        # no gradient (e.g. deep inside, equally far from the surface): mean scale
        scale = torch.where(length > 1e-9, 1.0 / length.clamp(min=1e-9), self._mean_scale[:, None])
        gradient = normal / length.clamp(min=1e-9)[..., None]
        return wp.from_torch(torch.cat([gradient, (result[..., 3] * scale)[..., None]], dim=-1))


def _mesh_to_body_transform(mesh_prim, body_prim) -> np.ndarray:
    """4x4 transform (row-vector convention) from mesh points to the body frame (without the body's scale, like physics
    poses)."""
    cache = UsdGeom.XformCache()
    body_tf = Gf.Transform(cache.GetLocalToWorldTransform(body_prim))
    body_pose = Gf.Matrix4d().SetRotate(body_tf.GetRotation()).SetTranslateOnly(body_tf.GetTranslation())
    return np.array(cache.GetLocalToWorldTransform(mesh_prim) * body_pose.GetInverse())


def _mesh_in_body_frame(mesh_prim, body_prim) -> tuple[np.ndarray, np.ndarray]:
    """Mesh vertices in the body frame (without the body's scale, like physics poses) and triangulated faces."""
    usd_mesh = UsdGeom.Mesh(mesh_prim)
    points = np.asarray(usd_mesh.GetPointsAttr().Get(), dtype=float)
    counts = np.asarray(usd_mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(usd_mesh.GetFaceVertexIndicesAttr().Get())

    faces, start = [], 0
    for count in counts:  # fan triangulation of polygons
        poly = indices[start : start + count]
        faces.extend([poly[0], poly[k], poly[k + 1]] for k in range(1, count - 1))
        start += count

    mesh_to_body = _mesh_to_body_transform(mesh_prim, body_prim)
    points_h = np.hstack([points, np.ones((len(points), 1))])
    return (points_h @ mesh_to_body)[:, :3], np.asarray(faces, dtype=np.int64)


def _to_uint8(image: torch.Tensor) -> np.ndarray:
    """Image with values in [0, 1] as a uint8 numpy array."""
    return (image.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()


def _load_background(path: str) -> np.ndarray:
    """Loads an RGB uint8 background from an image file or a Taxim dataPack (.npz, key ``f0``, BGR)."""
    if path.endswith(".npz"):
        bgr = np.load(path, allow_pickle=True)["f0"]
    else:
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read background image '{path}'.")
    return np.ascontiguousarray(bgr[..., ::-1]).astype(np.uint8)
