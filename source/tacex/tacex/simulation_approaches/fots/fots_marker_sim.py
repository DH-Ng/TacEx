from __future__ import annotations

import copy
import logging
import math
import numpy as np
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import cv2
import torchvision.transforms.functional as F

from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.sensors import FrameTransformer, FrameTransformerCfg
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_inv, quat_mul

from ...gelsight_sensor import GelSightSensor
from ...tactile_output import TactileOutput
from ..gelsight_simulator import GelSightSimulator
from ..gpu_taxim import TaximSimulator
from ..gpu_taxim.sim import TaximTorch
from .sim import MarkerMotion, deform_at_resolution

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .fots_marker_sim_cfg import FOTSMarkerSimulatorCfg


class FOTSMarkerSimulator(GelSightSimulator):
    """Wraps around the FOTS simulation for marker simulation of GelSight sensors inside Isaac Sim.

    The class uses an instance of the gpu_taxim simulator for generating the deformed height map.
    """

    cfg: FOTSMarkerSimulatorCfg

    def __init__(self, sensor: GelSightSensor, cfg: FOTSMarkerSimulatorCfg):
        super().__init__(sensor=sensor, cfg=cfg)

        if cfg.shear_source not in ("contact_point", "object_origin"):
            raise ValueError(f"Unknown shear_source '{cfg.shear_source}'.")
        if cfg.shear_source == "object_origin" and cfg.contact_object_prim_path_expr is None:
            raise ValueError("shear_source 'object_origin' needs 'contact_object_prim_path_expr'.")

        # tracks the pose of the contact object relative to the sensor
        self.frame_transformer = None
        if self.cfg.contact_object_prim_path_expr is not None:
            object_path = self._resolve_env_regex_ns(self.cfg.contact_object_prim_path_expr)
            self.frame_transformer = FrameTransformer(
                FrameTransformerCfg(
                    prim_path=self.sensor.cfg.prim_path,
                    target_frames=[FrameTransformerCfg.FrameCfg(prim_path=object_path)],
                )
            )

    def _initialize_impl(self):
        if self.cfg.device is None:
            # use same device as simulation
            self._device = self.sensor.device
        else:
            self._device = self.cfg.device

        self._num_envs = self.sensor._num_envs

        # todo make size adaptable? I mean with env_ids. This way we would always simulate everything
        self._indentation_depth = torch.zeros((self.sensor._num_envs), device=self.sensor._device)
        """Indentation depth, i.e. how deep the object is pressed into the gelpad.
        Values are in mm.

        Indentation depth is equal to the maximum pressing depth of the object in the gelpad.
        It is used for shifting the height map for the Taxim simulation.
        """

        # use Taxim for gpu based operations
        if (self.sensor.optical_simulator is not None) and (type(self.sensor.optical_simulator) is TaximSimulator):
            self._taxim: TaximTorch = self.sensor.optical_simulator._taxim
        else:
            raise RuntimeError(
                "Currently FOTS simulation approach has to be used in combination with GPU-Taxim as optical-simulator."
            )

        # tactile rgb image without indentation
        bg_img = self._taxim.background_img.movedim(0, 2).cpu().numpy()
        # marker layout of the sensor cfg (e.g. detected on the real sensor), else the grid of marker_params
        markers = self.sensor.cfg.marker_cfg.get_positions(self.cfg.tactile_img_res)
        self.marker_motion_sim = MarkerMotion(
            frame0_blur=bg_img,
            dilate_scale=self.cfg.dilate_scale,
            shear_max=self.cfg.shear_max,
            mm2pix=self.cfg.mm_to_pixel,
            num_markers_col=self.cfg.marker_params.num_markers_col,  # 20, #11
            num_markers_row=self.cfg.marker_params.num_markers_row,  # 15, #9
            tactile_img_width=self.cfg.tactile_img_res[0],  # default 320
            tactile_img_height=self.cfg.tactile_img_res[1],  # default 240
            lamb=self.cfg.lamb,
            x0=self.cfg.marker_params.x0,
            y0=self.cfg.marker_params.y0,
            marker_positions=None if markers is None else markers[0],
        )

        self.init_marker_pos = np.stack(
            (self.marker_motion_sim.init_marker_x_pos, self.marker_motion_sim.init_marker_y_pos), axis=-1
        )
        self.init_marker_pos = self.init_marker_pos.reshape(-1, 2)
        # if camera resolution is different than the tactile RGB res, scale img
        self.img_res = self.cfg.tactile_img_res

        # initial marker positions (num_markers, 2), written into the output by reset
        self._init_marker_pos_t = torch.tensor(self.init_marker_pos, dtype=torch.float32)

        # contact (x, y, theta) at the start of the current contact of every sensor
        self._start = torch.zeros((self.sensor._num_envs, 3), device=self._device)
        self._has_start = torch.zeros((self.sensor._num_envs), dtype=torch.bool, device=self._device)
        # pose of the contact object in the sensor frame at the last step, and how far it slid since the contact began
        self._object_pos = torch.zeros((self.sensor._num_envs, 3), device=self._device)
        self._object_quat = torch.zeros((self.sensor._num_envs, 4), device=self._device)
        self._shear = torch.zeros((self.sensor._num_envs, 2), device=self._device)
        # object origin on the gel (mm, image) when the contact began, for shear_source "object_origin"
        self._origin_start = torch.zeros((self.sensor._num_envs, 2), device=self._device)
        self._camera_pose = None  # filled on first use, the camera may not exist yet

        # need to initialize manually
        if self.frame_transformer is not None:
            self.frame_transformer._initialize_impl()
            self.frame_transformer._is_initialized = True

        # for visualization of the markers
        self.patch_array_dict = copy.deepcopy(generate_patch_array())

    def get_output_shape(self, data_type: str) -> tuple[int, ...]:
        if data_type != TactileOutput.MARKER_MOTION:
            return super().get_output_shape(data_type)
        # marker_params.num_markers for the default grid, else the number of marker positions of the sensor cfg
        num_markers = self.cfg.marker_params.num_markers
        if self.sensor.cfg.marker_cfg.positions is not None:
            num_markers = len(self.init_marker_pos)
        return (2, num_markers, 2)

    def marker_motion_simulation(self):
        """Simulates the marker positions into the sensor's ``marker_motion`` buffer (num_envs, 2, num_markers, 2):
        dim 1 = [initial, current] marker positions, last dim = [x, y] position in the tactile image."""
        out = self._output_buffers[TactileOutput.MARKER_MOTION]
        self._indentation_depth = self.sensor._indentation_depth
        height_map = self.sensor._data.output[
            TactileOutput.HEIGHT_MAP
        ]  # height map has shape (height, width) cause row-column format

        # up/downscale height map if camera res different than tactile img res
        if (height_map.shape[1], height_map.shape[2]) != (self.cfg.tactile_img_res[1], self.cfg.tactile_img_res[0]):
            height_map = F.resize(height_map, (self.cfg.tactile_img_res[1], self.cfg.tactile_img_res[0]))

        if self._device == "cpu":
            height_map = height_map.cpu()
            self._indentation_depth = self.sensor._indentation_depth.cpu()

        height_map_shifted = self._taxim._TaximTorch__get_shifted_height_map(self._indentation_depth, height_map)
        if self.cfg.gel_deformation:
            deformed_gel, contact_mask = deform_at_resolution(
                self._taxim._TaximTorch__compute_gel_pad_deformation, height_map_shifted, self.cfg.deformation_res
            )
            deformed_gel = deformed_gel.max() - deformed_gel
        else:
            # indentation of the object below the undeformed gel surface
            contact_mask = height_map_shifted < 0
            deformed_gel = (-height_map_shifted).clamp(min=0.0)
        device = deformed_gel.device

        # centre of the contact area (mm from the image centre) of all sensors
        area = contact_mask.sum(dim=(1, 2))
        in_contact = (self._indentation_depth.to(device) > 0.0) & (area > 0)
        height, width = contact_mask.shape[1:]
        x = contact_mask.sum(dim=1).float() @ torch.arange(width, device=device, dtype=torch.float32)
        y = contact_mask.sum(dim=2).float() @ torch.arange(height, device=device, dtype=torch.float32)
        x = (x / area.clamp(min=1) - width / 2) / self.marker_motion_sim.mm2pix
        y = (y / area.clamp(min=1) - height / 2) / self.marker_motion_sim.mm2pix

        # pose of the object in the sensor frame
        theta = torch.zeros_like(x)
        position = orientation = None
        if self.frame_transformer is not None:
            self.frame_transformer.update(dt=0.001)
            # currently only one target_frame is used
            position = self.frame_transformer.data.target_pos_source.torch[:, 0].to(device)
            orientation = self.frame_transformer.data.target_quat_source.torch[:, 0].to(device)
            theta = euler_xyz_from_quat(orientation)[2]

        current = torch.stack((x, y, theta), dim=-1)
        # a contact which begins now starts here
        start = torch.where(self._has_start.to(device)[:, None], self._start.to(device), current)
        shear = centre = None
        continuing = self._has_start.to(device) & in_contact
        if self.cfg.shear_source == "object_origin":
            centre = self._object_origin(position)
            self._origin_start = torch.where(continuing[:, None], self._origin_start.to(device), centre)
            shear = centre - self._origin_start
        elif position is not None and self._camera_pose is not False:
            shear = self._object_shear(current[:, :2], position, orientation, continuing)
        self._start, self._has_start = start, in_contact

        moved = self.marker_motion_sim.displacement(deformed_gel, contact_mask, start, current, shear, centre)
        moved = moved * in_contact[:, None, None]
        out[:, 1] = (self._init_marker_pos_t.to(device) + moved).to(out.device)

    def _camera_in_sensor(self):
        """Position (m) and axes (columns: right, up, back) of the sensor camera in the sensor prim frame, or None."""
        sensor_prim = sim_utils.find_first_matching_prim(self.sensor.cfg.prim_path)
        camera_prim = sensor_prim.GetChild(self.sensor.cfg.sensor_camera_cfg.prim_name)
        if not camera_prim.IsValid():
            logger.warning("No camera prim below '%s': shear from the contact centre.", sensor_prim.GetPath())
            return None
        cache = UsdGeom.XformCache()
        sensor, camera = (cache.GetLocalToWorldTransform(p) for p in (sensor_prim, camera_prim))
        # USD matrices act on row vectors: the rows of the rotation are the axes of the prim
        axes = [np.array(m.RemoveScaleShear().ExtractRotationMatrix()) for m in (sensor, camera)]
        offset = np.array(camera.ExtractTranslation() - Gf.Vec3d(sensor.ExtractTranslation()))
        rotation = axes[0] @ axes[1].T
        return axes[0] @ offset, rotation

    def _get_camera_pose(self, device):
        """Cached :meth:`_camera_in_sensor` as tensors, or False without a camera prim."""
        if self._camera_pose is None:
            camera = self._camera_in_sensor()
            self._camera_pose = False if camera is None else [
                torch.tensor(np.asarray(a), dtype=torch.float32, device=device) for a in camera
            ]  # fmt: skip
        return self._camera_pose

    def _object_origin(self, position):
        """The object's origin projected onto the gel, (N, 2) in mm from the image centre along image x and y."""
        camera = self._get_camera_pose(position.device)
        if camera is False:
            raise RuntimeError("shear_source 'object_origin' needs a camera prim below the sensor prim.")
        camera_pos, rotation = camera
        in_camera = (position - camera_pos) @ rotation
        return torch.stack((in_camera[:, 0], -in_camera[:, 1]), dim=-1) * 1000

    def _object_shear(self, centre, position, orientation, continuing):
        """How far (mm, image x and y) the object surface at the contact slid since the contact began.

        ``centre``: contact centre in the image (N, 2), mm from the image centre. Only the sideways motion of the point
        of the object which is now at the contact counts, step by step: sliding shears, rolling does not.

        This is our own variant (``shear_source`` "contact_point"), not the one of the FOTS paper (arXiv 2404.19217,
        eq. 12, ``shear_source`` "object_origin"), where a rolling ball shears too. It is also not taken from
        HydroShear (github.com/MMintLab/hydroshear): their FOTS baseline follows one point fixed on the object at the
        start of the contact, their own model sums the motion of many indenter points with a friction limit.
        """
        camera = self._get_camera_pose(centre.device)
        if camera is False:
            return None
        camera_pos, rotation = camera
        # contact centre on the gel surface in the sensor frame: image down is camera -y, the view is camera -z
        distance = torch.full_like(centre[:, 0], self.sensor.cfg.get_gel_surface_to_camera_distance_m())
        in_camera = torch.stack((centre[:, 0] / 1000, -centre[:, 1] / 1000, -distance), dim=-1)
        point = camera_pos + in_camera @ rotation.T

        # where the point of the object which is there now was at the last step
        turn = quat_mul(self._object_quat.to(centre.device), quat_inv(orientation))
        before = self._object_pos.to(centre.device) + quat_apply(turn, point - position)
        moved = torch.where(continuing[:, None], (point - before) @ rotation, torch.zeros_like(point))
        step = torch.stack((moved[:, 0], -moved[:, 1]), dim=-1) * 1000

        self._shear = torch.where(continuing[:, None], self._shear.to(centre.device) + step, torch.zeros_like(step))
        self._object_pos, self._object_quat = position.clone(), orientation.clone()
        return self._shear

    # def compute_indentation_depth(self):
    #     self.height_map = self.height_map / 1000 # convert height map from mm to meter
    #     min_distance_obj = self.height_map.amin((1,2))
    #     # smallest distance between object and sensor case
    #     dist_obj_sensor_case = min_distance_obj - self.cfg.gelpad_to_camera_min_distance

    #     # print("dist_obj_sensor_case", dist_obj_sensor_case)
    #     # if (dist_obj_sensor_case < 0):  # object is "inside the sensor", cause the object is closer to the camera than the edge of the sensor
    #     #     # print("Object is inside the sensor!!! Gelpad would be broken!!!")
    #     #     dist_obj_sensor_case = 0
    #     dist_obj_sensor_case = torch.where(dist_obj_sensor_case < 0, 0, dist_obj_sensor_case)

    #     self._indentation_depth[:] = torch.where(
    #         dist_obj_sensor_case <= self.cfg.gelpad_height,
    #         (self.cfg.gelpad_height - dist_obj_sensor_case)*1000,
    #         0
    #     )

    #     return self._indentation_depth

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = range(self._num_envs)
        env_ids = torch.as_tensor(env_ids, dtype=torch.long).cpu()
        # not in place: the flags may still be shared with the last simulation step
        has_start = self._has_start.clone()
        has_start[env_ids.to(has_start.device)] = False
        self._has_start = has_start
        # initial and current marker pos = initial marker pos
        out = self._output_buffers.get(TactileOutput.MARKER_MOTION)
        if out is not None:
            init_pos = self._init_marker_pos_t.to(out.device)
            out_ids = env_ids.to(out.device)
            out[out_ids, 0] = init_pos
            out[out_ids, 1] = init_pos

    def _debug_vis_callback(self, event):
        if self.sensor.prim_view is None:
            return
        self._update_marker_debug_window("fots_marker")

    def draw_markers(self, marker_uv: np.array, marker_size=3, img_w=320, img_h=240) -> np.array:
        """Visualize the marker flow like the ManiSkill-ViTac Simulator does.

        Reference:
        https://github.com/chuanyune/ManiSkill-ViTac2025/blob/a3d7df54bca9a2e57f34b37be3a3df36dc218915/Track_1/envs/tactile_sensor_sapienipc.py

        Args:
            marker_uv: Marker flow of a sensor. Shape is (2, num_markers, 2).
            marker_size: The size of the markers in the image. Defaults to 3.
            img_w: Width of the tactile image. Defaults to 320.
            img_h: Height of the tactile image. Defaults to 240.

        Returns:
            Image with the markers visualized as dots.
        """
        marker_uv_compensated = marker_uv + np.array([0.5, 0.5])

        marker_image = np.ones((img_h + 24, img_w + 24), dtype=np.uint8) * 255
        for i in range(marker_uv_compensated.shape[0]):
            uv = marker_uv_compensated[i]
            u = uv[0] + 12
            v = uv[1] + 12
            patch_id_u = math.floor((u - math.floor(u)) * self.patch_array_dict["super_resolution_ratio"])
            patch_id_v = math.floor((v - math.floor(v)) * self.patch_array_dict["super_resolution_ratio"])
            patch_id_w = math.floor(
                (marker_size - self.patch_array_dict["base_circle_radius"])
                * self.patch_array_dict["super_resolution_ratio"]
            )
            current_patch = self.patch_array_dict["patch_array"][patch_id_u, patch_id_v, patch_id_w]
            patch_coord_u = math.floor(u) - 6
            patch_coord_v = math.floor(v) - 6
            if marker_image.shape[1] - 12 > patch_coord_u >= 0 and marker_image.shape[0] - 12 > patch_coord_v >= 0:
                marker_image[
                    patch_coord_v : patch_coord_v + 12,
                    patch_coord_u : patch_coord_u + 12,
                ] = current_patch
        marker_image = marker_image[12:-12, 12:-12]

        return marker_image


def generate_patch_array(super_resolution_ratio=10):
    circle_radius = 3
    size_slot_num = 50
    base_circle_radius = 1.5

    patch_array = np.zeros(
        (
            super_resolution_ratio,
            super_resolution_ratio,
            size_slot_num,
            4 * circle_radius,
            4 * circle_radius,
        ),
        dtype=np.uint8,
    )
    for u in range(super_resolution_ratio):
        for v in range(super_resolution_ratio):
            for w in range(size_slot_num):
                img_highres = (
                    np.ones(
                        (
                            4 * circle_radius * super_resolution_ratio,
                            4 * circle_radius * super_resolution_ratio,
                        ),
                        dtype=np.uint8,
                    )
                    * 255
                )
                center = np.array(
                    [
                        circle_radius * super_resolution_ratio * 2,
                        circle_radius * super_resolution_ratio * 2,
                    ],
                    dtype=np.uint8,
                )
                center_offseted = center + np.array([u, v])
                radius = round(base_circle_radius * super_resolution_ratio + w)
                img_highres = cv2.circle(
                    img_highres,
                    tuple(center_offseted),
                    radius,
                    (0, 0, 0),
                    thickness=cv2.FILLED,
                    lineType=cv2.LINE_AA,
                )
                img_highres = cv2.GaussianBlur(img_highres, (17, 17), 15)
                img_lowres = cv2.resize(
                    img_highres,
                    (4 * circle_radius, 4 * circle_radius),
                    interpolation=cv2.INTER_CUBIC,
                )
                patch_array[u, v, w, ...] = img_lowres

    return {
        "base_circle_radius": base_circle_radius,
        "circle_radius": circle_radius,
        "size_slot_num": size_slot_num,
        "patch_array": patch_array,
        "super_resolution_ratio": super_resolution_ratio,
    }
