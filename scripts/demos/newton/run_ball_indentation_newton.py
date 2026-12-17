"""Ball indentation with a Newton FEM gelpad (Isaac Lab 3.0).

A Franka with a GelSight Mini presses its gelpad onto a fixed ball, slides a bit and lifts again. Everything is
simulated with Newton: the robot with MJWarp, the gelpad as a volumetric deformable (tet FEM) with VBD. The two
solvers are coupled with ``CouplerProxyCfg``. The ball is a static collider, which VBD handles directly.

The gelpad is a separate deformable object. Its back face (the side glued to the sensor case) is pinned to the pose
of the robot's ``gelsight_mini_gelpad`` link with nodal kinematic targets. The rigid gelpad of the robot asset is
only kept for its pose: its collider is disabled and it is hidden.

The tactile image is simulated with Taxim: a depth camera inside the sensor case looks at the deformed gel, the depth
image is turned into a height map (as in ``tacex.GelSightSensor``) and Taxim renders the tactile RGB image.

Requires Isaac Lab 3.0 (Isaac Sim 6.2, Python 3.12). TacEx itself is not ported to Isaac Lab 3.0 yet, so this script
does not import ``tacex``/``tacex_assets``. It only uses TacEx's data files and the pure torch Taxim core.

Usage:
    python scripts/demos/newton/run_ball_indentation_newton.py
    # without visualizer: one press, tactile images are saved
    python scripts/demos/newton/run_ball_indentation_newton.py --viz none --output_dir outputs/newton_ball
"""

from __future__ import annotations

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Ball indentation with a Newton FEM gelpad on a Franka.")
parser.add_argument("--depth_mm", type=float, default=1.0, help="Indentation depth of the press.")
parser.add_argument("--num_presses", type=int, default=None, help="Stop after this many presses (default without visualizer: 1).")
parser.add_argument("--output_dir", type=str, default=None, help="Save tactile images here.")
add_launcher_args(parser)
parser.set_defaults(visualizer=["kit"])
args_cli = parser.parse_args()

"""Rest everything follows."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonSoftContactCfg, VBDSolverCfg
from isaaclab_newton.sim.schemas import NewtonDeformableBodyPropertiesCfg
from isaaclab_newton.sim.spawners.materials import NewtonDeformableBodyMaterialCfg

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, DeformableObjectCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass, instantiate
from dataclasses import MISSING

TACEX_DIR = Path(__file__).resolve().parents[3]
ASSETS_DATA_DIR = TACEX_DIR / "source/tacex_assets/tacex_assets/data"
CALIB_DIR = ASSETS_DATA_DIR / "Sensors/GelSight_Mini/calibs/taxim/640x480"
TAXIM_DIR = TACEX_DIR / "source/tacex/tacex/simulation_approaches/gpu_taxim/sim"

##
# GelSight Mini geometry (from tacex_assets.sensors.gelsight_mini and the robot USD)
##

GEL_SIZE = (25.25e-3, 20.75e-3, 4e-3)
"""Gelpad size (x, y, thickness) [m] in the frame of the gelpad link."""
GEL_CENTER_OFFSET = (0.0, 0.5e-3)
"""Center (x, y) of the gelpad mesh in the frame of the gelpad link [m]. The back face is at z=0, the gel surface at
z=thickness."""
CAMERA_TO_GEL_BACK = 0.024
"""Distance from the sensor camera to the back face of the gel [m] (``gelpad_underside_to_camera_distance_m``)."""
VIEW_SIZE = (320 * 0.0634e-3, 240 * 0.0634e-3)
"""Width and height of the camera view at the gel surface [m] (``reference_img_res * mm_per_pixel``)."""
CAMERA_RES = (320, 240)

# Silicone gel, same estimate as the UIPC gelpad (StableNeoHookeanCfg): E = 0.15 MPa
YOUNGS_MODULUS = 0.15e6
POISSONS_RATIO = 0.45

GEL_CELL_SIZE = 0.5e-3
"""Edge length of the cells of the gel's tet grid [m]."""

BALL_RADIUS = 5e-3
BALL_POS = (0.5, 0.0, BALL_RADIUS)


def gelsight_camera_cfg() -> CameraCfg:
    """Depth camera inside the sensor case, configured like ``GelSightSensor._create_camera``."""
    focal_length = 1.0
    focus_distance = CAMERA_TO_GEL_BACK + GEL_SIZE[2]
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gelsight_mini_case/Camera",
        offset=CameraCfg.OffsetCfg(pos=(0.0, -0.0001, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="opengl"),
        width=CAMERA_RES[0],
        height=CAMERA_RES[1],
        data_types=["distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal_length,
            focus_distance=focus_distance,
            horizontal_aperture=VIEW_SIZE[0] * focal_length / focus_distance,
            vertical_aperture=VIEW_SIZE[1] * focal_length / focus_distance,
            # near plane in front of the gel's back face, so the camera sees the contact surface through the gel
            clipping_range=(CAMERA_TO_GEL_BACK + 0.5e-3, focus_distance + 0.001),
        ),
        depth_clipping_behavior="max",
    )


FRANKA_GSMINI_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ASSETS_DATA_DIR / "Robots/Franka/GelSight_Mini/Single_Adapter/physx_rigid_gelpad.usd"),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "panda_joint1": 0.0,
            "panda_joint2": 0.0,
            "panda_joint3": 0.0,
            "panda_joint4": -2.46,
            "panda_joint5": 0.0,
            "panda_joint6": 2.5,
            "panda_joint7": 0.741,
        },
    ),
    actuators={
        "panda_shoulder": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-4]"], joint_effort_limit=87.0, stiffness=400.0, damping=80.0
        ),
        "panda_forearm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[5-7]"], joint_effort_limit=12.0, stiffness=400.0, damping=80.0
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)


@configclass
class BallIndentationSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )
    robot: ArticulationCfg = FRANKA_GSMINI_CFG
    # static collider: VBD gets it via `include_static_shapes`
    ball = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/ball",
        init_state=AssetBaseCfg.InitialStateCfg(pos=BALL_POS),
        spawn=sim_utils.SphereCfg(
            radius=BALL_RADIUS,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.4, 0.2)),
        ),
    )
    # spawned away from the robot, moved under the sensor case at the start (see `GelpadPinning`)
    gelpad = DeformableObjectCfg(
        prim_path="{ENV_REGEX_NS}/gelpad",
        init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.0, 0.5, 0.1)),
        # regular tet grid, written by `gel_tet_mesh_usd` (TetWild crashes on this thin slab)
        spawn=sim_utils.UsdFileCfg(
            usd_path=MISSING,
            deformable_props=NewtonDeformableBodyPropertiesCfg(),
            physics_material=NewtonDeformableBodyMaterialCfg(
                density=1100.0,
                k_mu=YOUNGS_MODULUS / (2.0 * (1.0 + POISSONS_RATIO)),
                k_lambda=YOUNGS_MODULUS * POISSONS_RATIO / ((1.0 + POISSONS_RATIO) * (1.0 - 2.0 * POISSONS_RATIO)),
                particle_radius=5e-5,
            ),
        ),
    )
    gsmini_camera: CameraCfg = gelsight_camera_cfg()


PHYSICS_CFG = NewtonCfg(
    solver_cfg=CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name="rigid",
                solver_cfg=MJWarpSolverCfg(cone="elliptic", ls_iterations=50, integrator="implicitfast"),
                bodies=[r"/World/envs/env_[^/]+/Robot"],
            ),
            CouplerEntryCfg(
                name="soft",
                solver_cfg=VBDSolverCfg(iterations=10, rigid_body_particle_contact_buffer_size=256),
                all_particles=True,
                include_static_shapes=True,
            ),
        ],
        # The gel only touches the (static) ball, so no proxy is needed physically. But with an empty proxy list the
        # coupled solver does not step at all (Isaac Lab 3.0.0): proxy the hand, which is far away from gel and ball.
        proxies=[
            CouplerProxyMappingCfg(
                source="rigid", destination="soft", bodies=[r"/World/envs/env_[^/]+/Robot/panda_hand"]
            )
        ],
        iterations=1,
    ),
    soft_contact_cfg=NewtonSoftContactCfg(soft_contact_ke=1.0e4, soft_contact_kd=1.0e-3, soft_contact_mu=1.0),
    num_substeps=8,
)


@configclass
class DemoCfg:
    """Config tree for `launch_simulation`: physics backend and scene (camera -> needs Kit)."""

    # No gravity: Newton ignores the robot's ``disable_gravity`` (the arm would sag below its IK targets with these PD
    # gains), the ball is static and the weight of the ~2 g gel is negligible.
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(dt=1 / 60, gravity=(0.0, 0.0, 0.0), physics=PHYSICS_CFG)
    scene: BallIndentationSceneCfg = BallIndentationSceneCfg(num_envs=1, env_spacing=1.5)


def load_taxim():
    """Imports TacEx's torch Taxim core without importing `tacex` (which needs Isaac Lab 2.x)."""
    try:
        import torch_scatter  # noqa: F401
    except ImportError:
        # only `scatter_min` is used (for shadows): stand-in with torch's own scatter_reduce
        import types

        def scatter_min(src, index, dim=-1, out=None, dim_size=None):
            if out is None:
                shape = list(src.shape)
                shape[dim] = dim_size
                out = torch.full(shape, float("inf"), dtype=src.dtype, device=src.device)
            out.scatter_reduce_(dim, index.expand_as(src), src, reduce="amin", include_self=True)
            return out, None

        sys.modules["torch_scatter"] = types.SimpleNamespace(scatter_min=scatter_min)
    spec = importlib.util.spec_from_file_location(
        "taxim_core", TAXIM_DIR / "__init__.py", submodule_search_locations=[str(TAXIM_DIR)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["taxim_core"] = module
    spec.loader.exec_module(module)
    return module.Taxim


class GelpadPinning:
    """Glues the back face of the deformable gelpad to the robot's gelpad link with nodal kinematic targets."""

    def __init__(self, gelpad, robot):
        self.gelpad = gelpad
        self.robot = robot
        self.link_id = robot.find_bodies("gelsight_mini_gelpad")[0][0]
        # rest positions of the nodes in the frame of the gelpad link (back face at z=0, gel surface at z=thickness)
        rest_w = gelpad.data.default_nodal_state_w.torch[..., :3].clone()
        center = rest_w.mean(dim=1, keepdim=True)
        offset = torch.tensor([*GEL_CENTER_OFFSET, GEL_SIZE[2] / 2], device=rest_w.device)
        self.rest_local = rest_w - center + offset
        self.back_face = self.rest_local[..., 2] < 1e-4
        self.surface = self.rest_local[..., 2] > GEL_SIZE[2] - 1e-4
        self.targets = gelpad.data.nodal_kinematic_target.torch.clone()
        self.targets[..., 3] = torch.where(self.back_face, 0.0, 1.0)
        print(
            f"[INFO] gelpad: {self.rest_local.shape[1]} nodes, {int(self.back_face[0].sum())} pinned (back face),"
            f" {int(self.surface[0].sum())} on the gel surface"
        )

    def link_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        pose = self.robot.data.body_link_pose_w.torch[:, self.link_id]
        return pose[:, :3], pose[:, 3:7]

    def to_world(self, points_local: torch.Tensor) -> torch.Tensor:
        pos, quat = self.link_pose()
        quat = quat[:, None].expand(-1, points_local.shape[1], -1)
        return math_utils.quat_apply(quat, points_local) + pos[:, None]

    def to_local(self, points_w: torch.Tensor) -> torch.Tensor:
        pos, quat = self.link_pose()
        quat = quat[:, None].expand(-1, points_w.shape[1], -1)
        return math_utils.quat_apply_inverse(quat, points_w - pos[:, None])

    def place(self):
        """Moves the whole gelpad to its rest pose at the sensor case (at the start)."""
        nodal_state = self.gelpad.data.default_nodal_state_w.torch.clone()
        nodal_state[..., :3] = self.to_world(self.rest_local)
        nodal_state[..., 3:] = 0.0
        self.gelpad.write_nodal_state_to_sim_index(nodal_state)
        self.pin()
        self.gelpad.reset()

    def pin(self, dt: float = 0.0):
        """Sets the back face targets to the link pose predicted for the end of the next step.

        The targets stay fixed during a step, so pinning to the current pose would let the gel lag one step behind
        the sensor case (~2 mm when the arm moves fast).
        """
        points = self.to_world(self.rest_local)
        if dt > 0.0:
            pos, _ = self.link_pose()
            vel = self.robot.data.body_link_vel_w.torch[:, self.link_id]
            lin, ang = vel[:, None, :3], vel[:, None, 3:]
            points = points + dt * (lin + torch.cross(ang.expand_as(points), points - pos[:, None], dim=-1))
        self.targets[..., :3] = points
        self.gelpad.write_nodal_kinematic_target_to_sim_index(self.targets)

    def pin_in_coupled_solver(self, entry: str = "soft"):
        """Makes the pinned nodes kinematic in the coupled solver's VBD entry as well.

        The coupled solver steps VBD on its own model view, whose particle masses and flags are copies of the model's.
        ``DeformableObject`` only writes the kinematic targets' masses and flags into the model, so without this the
        pinned nodes stay dynamic in VBD (and the gel falls off). Positions are copied into the entry every step, so
        the targets themselves still come from :meth:`pin`. The pinned set never changes, so this runs once.
        """
        import warp as wp
        from isaaclab_newton.physics import NewtonManager

        solver = NewtonManager._solver
        if not hasattr(solver, "_entries"):
            return  # not coupled: the model arrays are the solver's
        offsets = wp.to_torch(self.gelpad._particle_offsets).long()
        pinned = (offsets[:, None] + self.back_face.nonzero()[:, 1].view(offsets.shape[0], -1)).flatten()
        soft = solver._entries[entry]
        local = wp.to_torch(soft.particle_global_to_local).long()[pinned]
        wp.to_torch(soft.view.particle_inv_mass)[local] = 0.0
        wp.to_torch(soft.view.particle_flags)[local] = 0

    def surface_displacement(self) -> torch.Tensor:
        """Largest displacement of the gel surface into the gel [m], i.e. the indentation depth."""
        local = self.to_local(self.gelpad.data.nodal_pos_w.torch)
        dz = self.rest_local[..., 2] - local[..., 2]
        return torch.where(self.surface, dz, 0.0).amax(dim=1)


def gel_tet_mesh_usd() -> Path:
    """Writes the gelpad as regular tet grid (5 tets per cell, centered at the origin) to ``~/.cache/tacex``."""
    # imported after Kit started: an earlier import would load the pip USD libraries instead of Kit's
    from pxr import Gf, Usd, UsdGeom, Vt

    counts = [max(1, round(size / GEL_CELL_SIZE)) for size in GEL_SIZE]
    axes = [np.linspace(-size / 2, size / 2, n + 1) for size, n in zip(GEL_SIZE, counts)]
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    points = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    def index(x, y, z):
        return (z * (counts[1] + 1) + y) * (counts[0] + 1) + x

    tets = []
    for z in range(counts[2]):
        for y in range(counts[1]):
            for x in range(counts[0]):
                v0, v1, v2, v3 = index(x, y, z), index(x + 1, y, z), index(x + 1, y, z + 1), index(x, y, z + 1)
                v4, v5, v6, v7 = (
                    index(x, y + 1, z),
                    index(x + 1, y + 1, z),
                    index(x + 1, y + 1, z + 1),
                    index(x, y + 1, z + 1),
                )
                if (x & 1) ^ (y & 1) ^ (z & 1):
                    tets += [(v0, v1, v4, v3), (v2, v3, v6, v1), (v5, v4, v1, v6), (v7, v6, v3, v4), (v4, v1, v6, v3)]
                else:
                    tets += [(v1, v2, v5, v0), (v3, v0, v7, v2), (v4, v7, v0, v5), (v6, v5, v2, v7), (v5, v2, v7, v0)]
    tets = np.array(tets)
    # positive volume for all tets
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    negative = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    tets[negative] = tets[negative][:, [0, 2, 1, 3]]

    dst = Path.home() / ".cache/tacex/newton" / f"gelpad_tet_{GEL_CELL_SIZE * 1e3:.2f}mm.usda"
    dst.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/gelpad")
    stage.SetDefaultPrim(root.GetPrim())
    tet_mesh = UsdGeom.TetMesh.Define(stage, "/gelpad/tet_mesh")
    tet_mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    tet_mesh.GetTetVertexIndicesAttr().Set(Vt.Vec4iArray([Gf.Vec4i(*map(int, tet)) for tet in tets]))
    tet_mesh.GetDisplayColorAttr().Set([Gf.Vec3f(0.2, 0.2, 0.8)])
    stage.GetRootLayer().Export(str(dst))
    print(f"[INFO] wrote {dst}: {len(points)} nodes, {len(tets)} tets")
    return dst


def newton_compatible_robot_usd(src: Path) -> Path:
    """Copy of the robot USD whose fixed joints have the parent link as ``body0``.

    Newton requires parent = ``physics:body0`` and child = ``physics:body1``. Some fixed joints of the TacEx Franka
    assets are authored the other way round (fine for PhysX). For a fixed joint, swapping the bodies together with
    their local frames describes the same constraint. The copy is flattened and written to ``~/.cache/tacex``.
    """
    # imported after Kit started: an earlier import would load the pip USD libraries instead of Kit's
    from pxr import Usd, UsdPhysics

    dst = Path.home() / ".cache/tacex/newton" / f"{src.stem}_newton.usda"
    dst.parent.mkdir(parents=True, exist_ok=True)
    Usd.Stage.Open(str(src)).Flatten().Export(str(dst))
    stage = Usd.Stage.Open(str(dst))
    # depth of each link in the kinematic tree, from the root link (joints as undirected edges)
    joints = [UsdPhysics.Joint(prim) for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)]
    edges = {}
    root = None
    for joint in joints:
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not body0 and body1:
            root = str(body1[0])  # joint to the world
        if body0 and body1:
            edges.setdefault(str(body0[0]), []).append(str(body1[0]))
            edges.setdefault(str(body1[0]), []).append(str(body0[0]))
    depth, queue = {root: 0}, [root]
    while queue:
        body = queue.pop(0)
        # a nested body (e.g. panda_link8 under panda_link7) also hangs off its ancestor
        neighbors = edges.get(body, []) + [other for other in edges if other.startswith(body + "/")]
        for other in neighbors:
            if other not in depth:
                depth[other] = depth[body] + 1
                queue.append(other)
    # swap bodies and local frames of fixed joints whose body0 is the child
    swapped = []
    for joint in joints:
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not (joint.GetPrim().IsA(UsdPhysics.FixedJoint) and body0 and body1):
            continue
        if depth.get(str(body0[0]), 0) <= depth.get(str(body1[0]), 0):
            continue
        joint.GetBody0Rel().SetTargets(body1)
        joint.GetBody1Rel().SetTargets(body0)
        for attr0, attr1 in (
            (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr()),
            (joint.GetLocalRot0Attr(), joint.GetLocalRot1Attr()),
        ):
            value0, value1 = attr0.Get(), attr1.Get()
            attr0.Set(value1)
            attr1.Set(value0)
        swapped.append(joint.GetPrim().GetName())
    stage.GetRootLayer().Save()
    print(f"[INFO] wrote {dst} (swapped bodies of {swapped})")
    return dst


def prepare_robot_gelpad(stage):
    """The rigid gelpad of the robot asset only provides the link pose: no collisions, not rendered.

    The case and plate colliders are disabled too: they overlap the gel's back layers (the plate reaches ~1.4 mm into
    the gel), which makes VBD push the soft gel out of them and explode. The gel's back face is pinned to the case.
    """
    # imported after Kit started: an earlier import would load the pip USD libraries instead of Kit's
    from pxr import UsdGeom, UsdPhysics

    for prim in stage.Traverse():
        path = str(prim.GetPath())
        is_gelpad = "/Robot/gelsight_mini_gelpad" in path
        if not (is_gelpad or "/Robot/gelsight_mini_case" in path):
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
        if is_gelpad and prim.IsA(UsdGeom.Mesh):
            UsdGeom.Imageable(prim).MakeInvisible()


def has_visualizer(args) -> bool:
    viz = args.visualizer
    viz = viz if isinstance(viz, (list, tuple)) else [] if viz is None else str(viz).split(",")
    return any(v and v != "none" for v in viz)


def press_waypoints(depth: float) -> list[tuple[float, float, float]]:
    """Gel surface center positions (relative to the top of the ball) of one press."""
    above = 8e-3
    slide = 3e-3
    return [
        (0.0, 0.0, above),
        (0.0, 0.0, -depth),
        (slide, 0.0, -depth),
        (-slide, 0.0, -depth),
        (0.0, 0.0, -depth),
        (0.0, 0.0, above),
    ]


def main():
    demo_cfg = DemoCfg()
    with launch_simulation(cfg=demo_cfg, launcher_args=args_cli) as physics_cfg:
        demo_cfg.sim.physics = physics_cfg
        demo_cfg.sim.device = args_cli.device if args_cli.device is not None else demo_cfg.sim.device
        sim = sim_utils.SimulationContext(demo_cfg.sim)
        sim.set_camera_view(eye=[0.56, -0.08, 0.05], target=[0.5, 0.0, 0.0])

        demo_cfg.scene.robot.spawn.usd_path = str(newton_compatible_robot_usd(Path(FRANKA_GSMINI_CFG.spawn.usd_path)))
        demo_cfg.scene.gelpad.spawn.usd_path = str(gel_tet_mesh_usd())
        scene = instantiate(demo_cfg.scene)
        prepare_robot_gelpad(sim.stage)
        sim.reset()

        robot = scene["robot"]
        # start in the default posture (the gel is placed at the sensor afterwards)
        joint_pos = robot.data.default_joint_pos.torch.clone()
        robot.write_joint_position_to_sim_index(position=joint_pos)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos))
        robot.set_joint_position_target_index(target=joint_pos)
        scene.write_data_to_sim()
        sim.forward()
        scene.update(0.0)
        camera = scene["gsmini_camera"]
        pinning = GelpadPinning(scene["gelpad"], robot)

        Taxim = load_taxim()
        with (CALIB_DIR / "params.json").open() as f:
            calib_width = json.load(f)["sensor"]["w"]
        taxim = Taxim(
            calib_folder=CALIB_DIR,
            backend="torch",
            device=sim.device,
            params={"sensor": {"pixmm": VIEW_SIZE[0] * 1000.0 / calib_width}},
        )

        # IK on the hand, targets for the gel surface center: offset hand -> gel surface center from the start pose
        hand_id = robot.find_bodies("panda_hand")[0][0]
        arm_joint_ids = robot.find_joints("panda_joint.*")[0]
        jacobi_id = hand_id - 1 if robot.is_fixed_base else hand_id
        ik = DifferentialIKController(
            DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
            num_envs=scene.num_envs,
            device=sim.device,
        )
        hand_pose = robot.data.body_link_pose_w.torch[:, hand_id]
        surface_center_local = torch.tensor([[*GEL_CENTER_OFFSET, GEL_SIZE[2]]], device=sim.device)
        surface_center_w = pinning.to_world(surface_center_local[:, None])[:, 0]
        # gel surface center in the hand frame
        surface_in_hand = math_utils.quat_apply_inverse(hand_pose[:, 3:7], surface_center_w - hand_pose[:, :3])
        hand_quat_target = hand_pose[:, 3:7].clone()

        pinning.place()
        pinning.pin_in_coupled_solver()

        ball_top = torch.tensor([[BALL_POS[0], BALL_POS[1], 2 * BALL_RADIUS]], device=sim.device) + scene.env_origins
        waypoints = [torch.tensor(w, device=sim.device) for w in press_waypoints(args_cli.depth_mm * 1e-3)]
        steps_per_segment = 90
        num_presses = args_cli.num_presses if args_cli.num_presses is not None else (0 if has_visualizer(args_cli) else 1)
        output_dir = Path(args_cli.output_dir) if args_cli.output_dir else None
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)

        print("[INFO]: Setup complete...")
        step, press = 0, 0
        # first move to the start of the press
        segment_start = surface_center_w.clone()
        while sim.is_running():
            segment, t = divmod(step, steps_per_segment)
            segment %= len(waypoints)
            if t == 0 and segment == 0 and step > 0:
                press += 1
                if num_presses and press >= num_presses:
                    break
            if t == 0:
                segment_start = (
                    ball_top + waypoints[segment - 1] if step >= steps_per_segment else segment_start
                )
            alpha = 0.5 - 0.5 * np.cos(np.pi * min(1.0, (t + 1) / (0.8 * steps_per_segment)))
            target_surface = segment_start + alpha * (ball_top + waypoints[segment] - segment_start)

            # IK: hand pose for the targeted gel surface center
            hand_pos_target = target_surface - math_utils.quat_apply(hand_quat_target, surface_in_hand)
            root_pose = robot.data.root_pose_w.torch
            hand_pose = robot.data.body_link_pose_w.torch[:, hand_id]
            target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
                root_pose[:, :3], root_pose[:, 3:7], hand_pos_target, hand_quat_target
            )
            ik.set_command(torch.cat([target_pos_b, target_quat_b], dim=-1))
            hand_pos_b, hand_quat_b = math_utils.subtract_frame_transforms(
                root_pose[:, :3], root_pose[:, 3:7], hand_pose[:, :3], hand_pose[:, 3:7]
            )
            jacobian = robot.data.body_link_jacobian_w.torch[:, jacobi_id, :, arm_joint_ids]
            joint_pos = robot.data.joint_pos.torch[:, arm_joint_ids]
            joint_pos_des = ik.compute(hand_pos_b, hand_quat_b, jacobian, joint_pos)
            robot.set_joint_position_target_index(target=joint_pos_des, joint_ids=arm_joint_ids)

            pinning.pin(sim.get_physics_dt())
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())

            # tactile image from the depth camera (same height map as tacex.GelSightSensor._get_height_map)
            depth = camera.data.output["distance_to_image_plane"][..., 0]
            height_map = (depth - CAMERA_TO_GEL_BACK - GEL_SIZE[2]).nan_to_num(posinf=0.0).clamp(-GEL_SIZE[2], 0.0)
            height_map = height_map * 1000.0
            press_depth = -height_map.amin(dim=(1, 2))
            tactile_rgb = taxim.render_direct(height_map, with_shadow=False, press_depth=press_depth, orig_hm_fmt=False)

            if step % 30 == 0:
                gel_depth = pinning.surface_displacement()
                surface_now = pinning.to_world(surface_center_local[:, None])[:, 0]
                gel_nodes = scene["gelpad"].data.nodal_pos_w.torch
                print(
                    f"[step {step:4d}] segment {segment} | gel surface center - ball top [mm]: target"
                    f" {(1000 * (target_surface - ball_top))[0].tolist()} actual"
                    f" {(1000 * (surface_now - ball_top))[0].tolist()} | gel nodes min z - ball top"
                    f" {1000 * (gel_nodes[0, :, 2].min() - ball_top[0, 2]):+.3f} mm | gel indentation"
                    f" {1000 * gel_depth[0]:.3f} mm | height map min {-press_depth[0]:.3f} mm"
                )
                if output_dir is not None:
                    import cv2

                    image = (tactile_rgb[0].movedim(0, 2).clamp(0, 1) * 255).byte().cpu().numpy()
                    cv2.imwrite(str(output_dir / f"tactile_{step:04d}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            step += 1


if __name__ == "__main__":
    main()
