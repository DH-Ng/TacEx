# SPDX-License-Identifier: GPL-3.0-only
"""Minimal multi-env scene: one GelSight Mini (Taxim) per env and indenters that are posed directly.

No robot and no physics: Taxim only needs the depth image of the sensor camera, so the indenters are plain prims
that are teleported in front of the camera, and the simulation only renders. Import only after the simulation launch
was started.
"""

from __future__ import annotations

import numpy as np
import tempfile
import torch
import trimesh
from pathlib import Path

from common import CameraModel
from gel_shapes import make_calib_folder
from isaacsim.core.utils.stage import get_current_stage
from pxr import UsdGeom, Vt

import isaaclab.sim as sim_utils
from isaaclab.sim.views import XformPrimView

from tacex import GelSightSensor

from tacex_assets import TACEX_ASSETS_DATA_DIR
from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG

SHAPES_DIR = Path(TACEX_ASSETS_DATA_DIR) / "Props" / "tactile_test_shapes"
PARK_Z = -1.0
"""Unused indenters wait here (behind the camera)."""


def usd_shape_names() -> list[str]:
    return sorted(p.stem for p in SHAPES_DIR.glob("*.usd"))


def sphere_name(diameter_mm: float) -> str:
    return f"sphere_{diameter_mm:g}mm".replace(".", "p")


def _spawn_sphere(prim_path: str, radius_m: float):
    """Finely tessellated sphere mesh (facets are far below the pixel size) below the Xform ``prim_path``."""
    stage = get_current_stage()
    sphere = trimesh.creation.icosphere(subdivisions=6, radius=radius_m)
    mesh = UsdGeom.Mesh.Define(stage, f"{prim_path}/mesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(sphere.vertices, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(sphere.faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(sphere.faces, dtype=np.int32).flatten()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)


class TactileScene:
    """``num_envs`` GelSight sensors looking along world +z, each with its own set of indenters."""

    def __init__(
        self,
        num_envs: int,
        sphere_diameters_mm: list[float],
        usd_shapes: list[str] | None = None,
        device: str = "cuda:0",
        with_shadow: bool = False,
        env_spacing: float = 0.1,
        render_steps: int = 2,
        gel_shape: str = "calib",
        gel_amplitude_mm: float = 1.0,
        contact_scale: float | None = None,
        deformation: dict | None = None,
    ):
        self.num_envs = num_envs
        self.render_steps = render_steps
        self.device = device
        # without Fabric, poses are written to USD, which the renderer picks up without stepping physics
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, device=device, use_fabric=False))
        self.sim.set_camera_view((0.12, -0.12, 0.12), (0.0, 0.0, 0.0))

        cols = int(np.ceil(np.sqrt(num_envs)))
        origins = [((i % cols) * env_spacing, (i // cols) * env_spacing, 0.0) for i in range(num_envs)]
        self.env_origins = torch.tensor(origins, dtype=torch.float32, device=device)
        for i, origin in enumerate(origins):
            sim_utils.create_prim(f"/World/envs/env_{i}", "Xform", translation=origin)
            sim_utils.create_prim(f"/World/envs/env_{i}/Sensor", "Xform")

        light = sim_utils.DomeLightCfg(intensity=2000.0)
        light.func("/World/light", light)

        # -- indenters: one movable Xform per env and object, the geometry is its child
        names = {sphere_name(d): d for d in sphere_diameters_mm} | dict.fromkeys(usd_shapes or [])
        for name, diameter in names.items():
            for i in range(num_envs):
                path = f"/World/envs/env_{i}/{name}"
                sim_utils.create_prim(path, "Xform", translation=(0.0, 0.0, PARK_Z))
                if diameter is not None:
                    _spawn_sphere(path, diameter / 2000.0)
                else:
                    spawn = sim_utils.UsdFileCfg(
                        usd_path=str(SHAPES_DIR / f"{name}.usd"),
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=False),
                        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                    )
                    spawn.func(f"{path}/geometry", spawn)

        # -- sensors
        sensor_cfg = GELSIGHT_MINI_TAXIM_CFG.replace(
            prim_path="/World/envs/env_.*/Sensor",
            update_period=0.0,
            data_types=["height_map", "tactile_rgb"],
            device=device,
            debug_vis=False,
        )
        sensor_cfg.optical_sim_cfg = sensor_cfg.optical_sim_cfg.replace(device=device, with_shadow=with_shadow)
        simulator = dict(deformation or {})
        if contact_scale is not None:
            simulator["contact_scale"] = contact_scale
        if simulator:
            sensor_cfg.optical_sim_cfg.taxim_parameters = {"simulator": simulator}
        calib_dir = tempfile.TemporaryDirectory(prefix="taxim_calib_")
        sensor_cfg.optical_sim_cfg.calib_folder_path = make_calib_folder(
            sensor_cfg.optical_sim_cfg.calib_folder_path, gel_shape, gel_amplitude_mm, calib_dir.name
        )
        self.sensor_cfg = sensor_cfg
        self.sensor = GelSightSensor(sensor_cfg)

        self.sim.reset()
        calib_dir.cleanup()  # Taxim has loaded the calibration

        # view order = env order
        self.objects = {
            name: XformPrimView(f"/World/envs/env_.*/{name}", device=device, validate_xform_ops=False) for name in names
        }
        self._poses = {name: self._parked_pose(idx) for idx, name in enumerate(self.objects)}
        width, height = sensor_cfg.sensor_camera_cfg.resolution
        if tuple(sensor_cfg.optical_sim_cfg.tactile_img_res) != (width, height):
            raise ValueError("These scripts expect the tactile image resolution to equal the camera resolution.")
        for _ in range(5):  # warm up the renderer
            obs = self.capture()
        K = self.sensor.camera.data.intrinsic_matrices[0].cpu().numpy()
        # nothing touches the gel here: the undeformed gel as Taxim renders it
        self.rest_height_mm = obs["gel_height_mm"][0].copy()
        self.background_bgr = obs["image_bgr"][0].copy()
        taxim = self.sensor.optical_simulator._taxim
        self.gel_map_mm = taxim._TaximTorch__get_gel_map_cached((height, width)).cpu().numpy().copy()
        if -self.gel_map_mm.min() > 0.9 * sensor_cfg.gelpad_dimensions.height * 1000:
            raise ValueError("The gel map is (almost) deeper than the gelpad height.")
        self.camera_model = CameraModel(
            width=width,
            height=height,
            fx=float(K[0, 0]),
            fy=float(K[1, 1]),
            cx=float(K[0, 2]),
            cy=float(K[1, 2]),
            gel_distance_mm=sensor_cfg.get_gel_surface_to_camera_distance_m() * 1000.0,
        )
        self.camera_offset_m = np.array(sensor_cfg.sensor_camera_cfg.camera_pos_offset)

    @staticmethod
    def close_active():
        """Shuts down a running simulation; without this, closing the app never returns."""
        sim = sim_utils.SimulationContext.instance()
        if sim is None:
            return
        # otherwise Isaac Lab keeps rendering once the timeline is stopped
        sim._disable_app_control_on_stop_handle = True
        sim.stop()
        sim.clear_all_callbacks()
        sim.clear_instance()

    @property
    def contact_scale(self) -> float:
        """Taxim keeps the gel on the object where it is deeper than this fraction of the indentation depth."""
        return float(self.sensor.optical_simulator._taxim.sim_params.contact_scale)

    @property
    def pixmm(self) -> float:
        """Pixel size (calibration resolution) with which Taxim shades the gel."""
        return float(self.sensor.optical_simulator._taxim.sensor_params.pixmm)

    def _parked_pose(self, index: int) -> torch.Tensor:
        pose = torch.zeros((self.num_envs, 7), device=self.device)
        pose[:, :3] = self.env_origins + torch.tensor([0.0, 0.05 * index, PARK_Z], device=self.device)
        pose[:, 3] = 1.0
        return pose

    def place(self, placements: list[tuple[str, np.ndarray, np.ndarray] | None]):
        """Parks all indenters, then places one per env.

        Args:
            placements: Per env ``(object name, position of its origin in the camera frame in mm, quat wxyz)`` or None.
        """
        self._poses = {name: self._parked_pose(idx) for idx, name in enumerate(self.objects)}
        for env_id, placement in enumerate(placements):
            if placement is None:
                continue
            name, pos_cam_mm, quat = placement
            # the camera frame is axis aligned with the sensor (= env) frame, only translated
            pos = np.asarray(pos_cam_mm) / 1000.0 + self.camera_offset_m
            self._poses[name][env_id, :3] = self.env_origins[env_id] + torch.tensor(
                pos, dtype=torch.float32, device=self.device
            )
            self._poses[name][env_id, 3:] = torch.tensor(quat, dtype=torch.float32, device=self.device)

    def capture(self) -> dict[str, np.ndarray]:
        """Renders the current placement.

        Returns:
            ``height_mm`` (N, H, W), ``gel_height_mm`` (N, H, W; the deformed gel that Taxim shades), ``touching``
            (N, H, W; bool, pixels where Taxim lets the gel lie on the object) and
            ``image_bgr`` (N, H, W, 3; uint8).
        """
        for name, view in self.objects.items():
            view.set_world_poses(self._poses[name][:, :3], self._poses[name][:, 3:])
        for _ in range(self.render_steps):
            self.sim.render()
        self.sensor.update(self.sim.get_physics_dt(), force_recompute=True)
        height = self.sensor.data.output["height_map"]
        rgb = self.sensor.data.output["tactile_rgb"]
        taxim = self.sensor.optical_simulator._taxim
        with torch.no_grad():
            # Taxim has no public accessor for the deformed gel
            gel, touching = taxim._TaximTorch__compute_gel_pad_deformation(height.to(taxim.device))
        return {
            "height_mm": height.cpu().numpy().copy(),
            "gel_height_mm": gel.cpu().numpy(),
            "touching": touching.cpu().numpy(),
            "image_bgr": (rgb.clamp(0, 1) * 255).round().to(torch.uint8).flip(-1).cpu().numpy(),
        }
