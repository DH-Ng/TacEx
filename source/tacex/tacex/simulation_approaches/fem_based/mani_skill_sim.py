from __future__ import annotations

import copy
import math
import re
import numpy as np
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import cv2
import omni.usd

from ...gelsight_sensor import GelSightSensor
from ..gelsight_simulator import GelSightSimulator
from .sim import FemBasedMarkerSim

if TYPE_CHECKING:
    from .mani_skill_sim_cfg import ManiSkillSimulatorCfg
    from tacex_uipc.objects import UipcObject


class ManiSkillSimulator(GelSightSimulator):
    """Wrapper for ManiSkill-ViTac simulator for GelSight sensors.

    Instead of IPC, we use UIPC.
    The original ManiSkill-ViTac simulator can be found here https://github.com/chuanyune/ManiSkill-ViTac2025.git
    """

    cfg: ManiSkillSimulatorCfg

    def __init__(self, sensor: GelSightSensor, cfg: ManiSkillSimulatorCfg):
        super().__init__(sensor=sensor, cfg=cfg)

    def _initialize_impl(self):
        # sensor looks up its gelpad (cfg.gelpad_prim_path) when it initializes
        self.gelpad_uipc: UipcObject | None = self.sensor.gelpad_obj
        if self.gelpad_uipc is None:
            raise RuntimeError(
                "ManiSkillSimulator needs the UIPC gelpad: set `gelpad_prim_path` in the GelSightSensorCfg or pass"
                " `gelpad_obj` to the GelSightSensor."
            )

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

        self.camera = self.sensor.camera
        # marker layout of the sensor cfg (e.g. detected on the real sensor), else a grid from the marker interval
        markers = self.sensor.cfg.get_marker_positions(self.cfg.tactile_img_res)
        self.marker_motion_sim: FemBasedMarkerSim = FemBasedMarkerSim(
            self.gelpad_uipc,
            self.sensor,
            tactile_img_width=self.cfg.tactile_img_res[0],
            tactile_img_height=self.cfg.tactile_img_res[1],
            marker_interval_range=self.cfg.marker_interval_range,
            # normalize=True,
            marker_positions=None if markers is None else markers[0],
        )

        self.marker_motion_sim._gen_marker_grid()

        # for visualization of the markers
        self.patch_array_dict = copy.deepcopy(generate_patch_array())

    def get_output_shape(self, data_type: str) -> tuple[int, ...]:
        if data_type != "marker_motion":
            return super().get_output_shape(data_type)
        positions = self.marker_motion_sim.marker_positions
        num_markers = self.cfg.marker_params.num_markers if positions is None else len(positions)
        return (2, num_markers, 2)

    def marker_motion_simulation(self):
        """Simulates the marker flow into the sensor's ``marker_motion`` buffer (num_envs, 2, num_markers, 2):
        dim 1 = [initial, current] marker positions, last dim = [x, y]. Only env 0 so far."""
        # update camera data
        # self._ALL_INDICES = torch.arange(self.sensor._num_envs, device=self._device, dtype=torch.long)
        # self.camera._update_poses(self._ALL_INDICES) # doesnt update time sampled buffers
        marker_flow = self.marker_motion_sim.gen_marker_flow()
        # todo do it properly for multi env, currently marker flow has shape [2, num_markers, 2] and we want [num_envs, 2, num_markers, 2]
        out = self._output_buffers["marker_motion"]
        out[0] = marker_flow.to(out.device) if torch.is_tensor(marker_flow) else torch.as_tensor(marker_flow)

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = range(self._num_envs)
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self._indentation_depth.device)
        self._indentation_depth[env_ids] = 0.0
        # no-contact state: current marker positions = initial ones. Only env 0 is simulated so far; the initial
        # positions come from the undeformed reference surface, independent of the (possibly not yet updated) camera
        # pose. The other rows stay zero.
        out = self._output_buffers.get("marker_motion")
        if out is not None and bool((env_ids == 0).any()):
            self.marker_motion_simulation()
            out[0, 1] = out[0, 0]
        # self.init_marker_pos = (self.marker_motion_sim.init_marker_x_pos, self.marker_motion_sim.init_marker_y_pos)

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Creates an USD attribute for the sensor asset, which can visualize the tactile image.

        Select the GelSight sensor case whose output you want to see in the Isaac Sim GUI,
        i.e. the `gelsight_mini_case` Xform (not the mesh!).
        Scroll down in the properties panel to "Raw Usd Properties" and click "Extra Properties".
        There is an attribute called "show_tactile_image".
        Toggle it on to show the sensor output in the GUI.

        If only optical simulation is used, then only an optical img is displayed.
        If only the marker simulatios is used, then only an image displaying the marker positions is displayed.
        If both, optical and marker simulation, are used, then the images are overlaid.
        """
        # note: parent only deals with callbacks. not their visibility
        if debug_vis:
            if not hasattr(self, "_debug_windows"):
                # dict of windows that show the simulated tactile images, if the attribute of the sensor asset is turned on
                self._debug_windows = {}
                self._debug_img_providers = {}
                # todo check if we can make implementation more efficient than dict of dicts
                if "marker_motion" in self.sensor.cfg.data_types:
                    self._debug_windows = {}
                    self._debug_img_providers = {}

            # current marker world positions as spheres (own prims below /Visuals, not visible in depth images)
            if getattr(self, "_draw", None) is None:
                from tacex_uipc.utils import DebugDraw

                name = re.sub(r"[^A-Za-z0-9_]", "_", self.sensor.cfg.prim_path.strip("/"))
                self._draw = DebugDraw(
                    f"/Visuals/GelSight/{name}/fem_markers", point_radius=1.5e-4, color=(1.0, 0.0, 0.0)
                )
            self._draw.set_visibility(True)
        elif getattr(self, "_draw", None) is not None:
            self._draw.set_visibility(False)

    def _debug_vis_callback(self, event):
        if self.sensor._prim_view is None:
            return

        # Update the GUI windows_prim_view
        for i, prim in enumerate(self.sensor._prim_view.prims):
            if "marker_motion" in self.sensor.cfg.data_types:
                show_img = prim.GetAttribute("debug_marker_motion").Get()
                if show_img:
                    if str(i) not in self._debug_windows:
                        # create a window
                        window = omni.ui.Window(
                            self.sensor._prim_view.prim_paths[i] + "/fem_marker",
                            width=self.cfg.tactile_img_res[0],
                            height=self.cfg.tactile_img_res[1],
                        )
                        self._debug_windows[str(i)] = window
                        # create image provider
                        self._debug_img_providers[str(i)] = (
                            omni.ui.ByteImageProvider()
                        )  # default format omni.ui.TextureFormat.RGBA8_UNORM

                    marker_flow_i = self.sensor.data.output["marker_motion"][i]

                    # frame = self._create_marker_img(marker_flow_i)

                    # draw current marker positions like ManiSkill-ViTac does
                    frame = self.draw_markers(
                        marker_flow_i[1].cpu().numpy(),
                        img_w=self.cfg.tactile_img_res[0],
                        img_h=self.cfg.tactile_img_res[1],
                    )

                    # create tactile rgb img with markers
                    if "tactile_rgb" in self.sensor.cfg.data_types:
                        if (
                            self.sensor.cfg.optical_sim_cfg.tactile_img_res
                            == self.sensor.cfg.marker_motion_sim_cfg.tactile_img_res
                        ):
                            # todo add upscaling of tactile_rgb, if not same size
                            tactile_rgb = self.sensor.data.output["tactile_rgb"][i].cpu().numpy() * 255
                            frame = tactile_rgb * np.dstack([frame.astype(np.float64) / 255] * 3)

                    frame = frame.astype(np.uint8)
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2RGBA)

                    height, width, channels = frame.shape

                    with self._debug_windows[str(i)].frame:
                        self._debug_img_providers[str(i)].set_bytes_data(
                            frame.flatten().data, [width, height]
                        )  # method signature: (numpy.ndarray[numpy.uint8], (width, height))
                        omni.ui.ImageWithProvider(
                            self._debug_img_providers[str(i)]
                        )  # , fill_policy=omni.ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT -> fill_policy by default: specifying the width and height of the item causes the image to be scaled to that size
                elif str(i) in self._debug_windows:
                    # remove window/img_provider from dictionary and destroy them
                    self._debug_windows.pop(str(i)).destroy()
                    self._debug_img_providers.pop(str(i)).destroy()

        # draw marker world positions (no markers before the first marker simulation)
        if (
            self.sensor.cfg.debug_vis
            and getattr(self, "_draw", None) is not None
            and self.marker_motion_sim.curr_marker_pts is not None
        ):
            curr_marker_pts_3d = self.marker_motion_sim.transform_camera_to_world_frame(
                # same device as the camera pose used for the transform
                torch.tensor(self.marker_motion_sim.curr_marker_pts, device=self.camera.device, dtype=torch.float32)
            )
            self._draw.set_points(curr_marker_pts_3d.cpu().numpy())

    def _create_marker_img(self, marker_data):
        """Visualization of marker flow like in the original FOTS simulation.

        Marker data needs to have the shape [2, num_markers, 2]
        - dim=0: init and current markers
        - dim=2: x and y values of the marker position

        Args:
            marker_data: marker flow data with shape [2, num_markers, 2]
        """
        # for visualization -> white background with black dots
        color = (0, 0, 0)
        arrow_scale = 1  # 10 #0.0001 #0.25

        frame = np.ones((self.cfg.tactile_img_res[1], self.cfg.tactile_img_res[0])).astype(np.uint8)

        # marker data has shape [2, num_markers, 2], where first dim = init and current marker position
        init_marker_pos = marker_data[0].cpu().numpy()
        current_marker_pos = marker_data[1].cpu().numpy()

        num_markers = marker_data.shape[1]
        for marker_index in range(num_markers):
            init_x_pos = int(init_marker_pos[marker_index][0])
            init_y_pos = int(init_marker_pos[marker_index][1])

            x_pos = int(current_marker_pos[marker_index][0])
            y_pos = int(current_marker_pos[marker_index][1])

            if (x_pos >= frame.shape[1]) or (x_pos < 0) or (y_pos >= frame.shape[0]) or (y_pos < 0):
                continue
            # cv2.circle(frame,(column,row), 6, (255,255,255), 1, lineType=8)

            pt1 = (init_x_pos, init_y_pos)
            pt2 = (int(x_pos + arrow_scale * (x_pos - init_x_pos)), int(y_pos + arrow_scale * (y_pos - init_y_pos)))

            cv2.arrowedLine(frame, pt1, pt2, color, 2, tipLength=0.2)

        frame = cv2.normalize(frame, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)

        return frame

    def draw_markers(self, marker_uv: np.array, marker_size: int = 3, img_w: int = 320, img_h: int = 240) -> np.array:
        """Visualize the marker flow like the ManiSkill-ViTac Simulator does.

        Reference:
        https://github.com/chuanyune/ManiSkill-ViTac2025/blob/a3d7df54bca9a2e57f34b37be3a3df36dc218915/Track_1/envs/tactile_sensor_sapienipc.py

        Args:
            marker_uv: Marker flow of a sensor. Shape is (num_markers, 2).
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
