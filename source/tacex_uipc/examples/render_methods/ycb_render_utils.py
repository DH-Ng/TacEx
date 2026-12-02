"""Shared helpers of the YCB rendering examples.

Import this module only after the Isaac Sim app was launched.
"""

from __future__ import annotations

import pathlib
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import create_rotation_matrix_from_view, quat_from_matrix

from tacex_uipc.objects import (
    RenderMeshCfg,
    UipcDeformableObject,
    UipcDeformableObjectCfg,
    UipcRigidObject,
    UipcRigidObjectCfg,
)
from tacex_uipc.utils import TetMeshCfg, VoxelTetMeshCfg

YCB_DIR = f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned"

YCB_HALF_EXTENTS = {
    "cracker_box": ("003_cracker_box", (0.082, 0.1067, 0.0359)),
    "sugar_box": ("004_sugar_box", (0.0463, 0.0881, 0.0226)),
    "soup_can": ("005_tomato_soup_can", (0.0338, 0.0509, 0.0339)),
    "mustard_bottle": ("006_mustard_bottle", (0.048, 0.0957, 0.0291)),
    "tuna_can": ("007_tuna_fish_can", (0.0428, 0.0168, 0.0428)),
    "meat_can": ("010_potted_meat_can", (0.0508, 0.0418, 0.0288)),
    "banana": ("011_banana", (0.0986, 0.0193, 0.037)),
    "foam_brick": ("061_foam_brick", (0.0389, 0.0256, 0.0263)),
}
"""Short name -> (asset file name, half extents of the mesh in its local Y-down frame, in m)."""

UPRIGHT = (0.0, 0.0, 0.7071068, -0.7071068)
"""Rotation (w, x, y, z) which turns the Y-down YCB assets upright in the Z-up stage. The front then faces -Y."""

RENDER_METHODS = {
    "tet_surface": "the tet mesh surface replaces the USD mesh (default without render_mesh_cfg): UVs are lost",
    "surface": "fTetWild tet mesh, original textured mesh embedded in the closest sim surface triangle",
    "tetrahedral": "coarse voxel tet cage, original textured mesh embedded in the enclosing tetrahedron",
    "deformation": "voxel tet cage, render mesh colored by the elastic energy density instead of its texture",
}


def spawn_ycb(
    prim_path: str,
    name: str,
    method: str,
    pos: tuple[float, float],
    clearance: float = 0.05,
    rigid: bool = False,
    youngs_modulus: float = 0.05,
    mass_density: float = 500.0,
    voxel_resolution: int = 10,
    show_sim_mesh: bool = False,
) -> UipcDeformableObject | UipcRigidObject:
    """Spawns a textured YCB object as UIPC object, rendered with the given method.

    The ``UipcSim`` has to be created first.

    Args:
        prim_path: Prim path of the object.
        name: Key of :data:`YCB_HALF_EXTENTS`.
        method: Key of :data:`RENDER_METHODS`.
        pos: Position (x, y) of the object.
        clearance: Gap between the lowest point of the render mesh and the ground [m].
        rigid: Simulate as affine body instead of a deformable body.
        youngs_modulus: Young's modulus of deformable objects [MPa].
        mass_density: Mass density [kg/m^3].
        voxel_resolution: Voxels along the longest axis of the voxel tet cages.
        show_sim_mesh: Show the simulation mesh (wireframe, or triangle outlines for ``"tet_surface"``).
    """
    if method not in RENDER_METHODS:
        raise ValueError(f"Unknown render method '{method}'. Options: {list(RENDER_METHODS)}.")
    if rigid and method == "deformation":
        raise ValueError("The deformation visualization needs a deformable object.")

    asset, half_extents = YCB_HALF_EXTENTS[name]
    height = half_extents[1] + clearance
    render_mesh_cfg = None
    if method in ("tetrahedral", "deformation"):
        # voxel tet meshes keep the USD mesh as render mesh with the tetrahedral mapping automatically
        mesh_cfg = VoxelTetMeshCfg(resolution=voxel_resolution)
        # the cage overshoots the USD mesh by up to one voxel and must not start inside the ground
        height += 2.0 * max(half_extents) / voxel_resolution
    else:
        mesh_cfg = TetMeshCfg(edge_length_r=0.1)
        if method == "surface":
            render_mesh_cfg = RenderMeshCfg(mapping="surface")

    kwargs = {
        "prim_path": prim_path,
        "spawn": sim_utils.UsdFileCfg(usd_path=f"{YCB_DIR}/{asset}.usd"),
        "init_state": AssetBaseCfg.InitialStateCfg(pos=(pos[0], pos[1], height), rot=UPRIGHT),
        "mesh_cfg": mesh_cfg,
        "render_mesh_cfg": render_mesh_cfg,
        "mass_density": mass_density,
        "debug_vis": show_sim_mesh,
    }
    if rigid:
        return UipcRigidObject(
            UipcRigidObjectCfg(constitution_cfg=UipcRigidObjectCfg.AffineBodyConstitutionCfg(), **kwargs)
        )
    return UipcDeformableObject(
        UipcDeformableObjectCfg(
            constitution_cfg=UipcDeformableObjectCfg.StableNeoHookeanCfg(
                youngs_modulus=youngs_modulus, poisson_rate=0.4
            ),
            debug_deformation_vis=method == "deformation",
            deformation_vis_cfg=UipcDeformableObjectCfg.DeformationVisCfg(colormap="turbo", log_scale=True),
            **kwargs,
        )
    )


def reset_objects(uipc_sim, objects: list):
    """Puts all objects back to their initial state."""
    for obj in objects:
        if isinstance(obj, UipcRigidObject):
            obj.write_root_pose_to_sim(obj.data.default_root_state)
            obj.write_root_velocity_to_sim(torch.zeros((1, 6)))
        else:
            obj.write_default_state_to_sim()
        obj.reset()
    uipc_sim.reset()


def design_scene():
    """Spawns the ground plane and the lights."""
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

    dome_cfg = sim_utils.DomeLightCfg(intensity=800.0, color=(1.0, 1.0, 1.0))
    dome_cfg.func("/World/DomeLight", dome_cfg)
    sun_cfg = sim_utils.DistantLightCfg(intensity=1500.0, angle=1.0)
    sun_cfg.func("/World/Sun", sun_cfg, orientation=(0.8536, 0.3536, 0.3536, 0.1464))  # ~45 deg from above


class ImageRecorder:
    """Saves images of an offscreen camera, e.g. to compare the rendering without a GUI."""

    def __init__(
        self,
        save_dir: str,
        eye: tuple[float, float, float],
        target: tuple[float, float, float],
        resolution: tuple[int, int] = (1280, 720),
    ):
        """Spawns the camera at ``eye``, looking at ``target``. Call before ``sim.reset()``."""
        self.save_dir = pathlib.Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        rotation = quat_from_matrix(create_rotation_matrix_from_view(torch.tensor([eye]), torch.tensor([target]), "Z"))
        self.camera = Camera(
            CameraCfg(
                prim_path="/World/RecorderCamera",
                width=resolution[0],
                height=resolution[1],
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.01, 100.0)),
                offset=CameraCfg.OffsetCfg(pos=eye, rot=tuple(rotation[0].tolist()), convention="opengl"),
            )
        )

    def save(self, sim: sim_utils.SimulationContext, name: str, num_renders: int = 8):
        """Renders the current state and saves it as ``<save_dir>/<name>.png``."""
        from PIL import Image

        # a few render calls, so that the renderer catches up with the latest mesh points
        for _ in range(num_renders):
            sim.render()
        self.camera.update(dt=0.0, force_recompute=True)
        rgb = self.camera.data.output["rgb"][0, ..., :3].cpu().numpy()
        path = self.save_dir / f"{name}.png"
        Image.fromarray(rgb).save(path)
        print(f"[INFO]: Saved {path}", flush=True)
