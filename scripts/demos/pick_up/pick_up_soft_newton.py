"""Franka with two GelSight Mini gelpads simulated as Newton VBD deformables picks up a rigid cube.

The robot and the cube are simulated by MJWarp, the soft gelpads by VBD (``CouplerProxyCfg``, see
``docs/source/concepts/coupled_solvers.rst`` of Isaac Lab). The back nodes of each gelpad are pinned to the rigid gelpad
link of the robot (Newton has no deformable-to-rigid attachment for volume meshes).

Usage:
    uv run --extra isaacsim python scripts/demos/pick_up/pick_up_soft_newton.py --viz newton_gl
    # soft cube instead of the rigid one (experimental, uses more substeps and solver iterations: about 3x slower)
    ... pick_up_soft_newton.py --viz newton_gl --soft_cube
    # grasp one of the tactile test shapes, its relief facing one of the pads, with the tactile images in the viewer
    ... pick_up_soft_newton.py --viz newton_gl --shape obj_06_parallel_lines
    # hold the arm still and press all tactile test shapes into one pad, one after another
    ... pick_up_soft_newton.py --viz newton_gl --press
    # gelpads as finer regular tet grid instead of the precomputed tet mesh of the UIPC asset
    ... pick_up_soft_newton.py --viz newton_gl --gel_mesh grid
    # compare with ADMM coupling; solver settings are fields of `Tuning`
    ... pick_up_soft_newton.py --viz newton_gl --coupler admm [--pinning admm] [--set substeps=8 admm_rho=100]
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import time
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation


@dataclasses.dataclass
class Tuning:
    """Solver and controller settings that rarely change. Override on the command line: ``--set substeps=8``."""

    # time stepping and VBD
    physics_hz: int = 60  # physics and coupling rate
    substeps: int = 4  # Newton substeps per step
    vbd_iterations: int = 40  # with 10 the free gel surface runs ~3 mm ahead of its pinned back when the arm moves
    contact_buffer: int = 8192  # VBD rigid_body_particle_contact_buffer_size
    # gels and soft contact
    cell_size_mm: float = 1.0  # edge length of the gel tet grid cells
    poissons_ratio: float = 0.45
    soft_ke: float | None = None  # penalty soft contact stiffness, None: 0 with ADMM (rigid object), 1e4 otherwise
    soft_kd: float | None = None  # soft contact damping, None: 0 with ADMM (rigid object), 1e-3 otherwise
    # grip force feedback (--coupler vbd)
    contact_stiffness: float = 8.0e4  # gel contact stiffness per finger [N/m], a spring inside the finger drive
    fb_damping: float = 150.0  # extra finger drive damping while the pad touches the object [N s/m]
    fb_tangential: bool = False  # also friction + weight reaction (GUI checkbox)
    fb_torque: bool = False  # also the torque on the pads, needs fb_tangential (GUI checkbox)
    case_feedback: float = 0.0  # proxy relaxation of the case bodies, 0: the pads do not act back on the robot
    # two-way proxy coupling (--coupler proxy, --soft_cube)
    proxy_mode: str = "lagged"  # or "staggered"
    proxy_relaxation: float = 1.0
    relaxation_mode: str = "fixed"  # or "aitken"
    relaxation_min: float = 0.02
    proxy_mass_scale: float = 1.0  # mass scale of the cube proxy in the soft solver
    # ADMM coupling (--coupler admm)
    admm_iterations: int = 2
    admm_rho: float = 50.0
    admm_gamma: float = 0.0
    admm_baumgarte: float = 0.0
    rigid_alm: bool = True  # VBD rigid_compliant_alm
    attach_stiffness: float = 1.0e4  # stiffness of one ADMM attachment [N/m] (--pinning admm)
    # soft cube (--soft_cube)
    cube_cell_mm: float = 5.0  # a 2 mm mesh sags heavily under its own weight (VBD does not converge)
    self_contact_radius: float = 4e-4
    # self-contact caps the speed of every node at about 0.85 * margin / 2 per substep. A much larger margin (20 mm)
    # leaves gel nodes stuck to the cube, which pulls them into long strings
    self_contact_margin: float = 4e-3
    self_contact_exclusion: float = 0.1  # ignore contacts of nodes closer than this at rest: only gel <-> cube is left
    air_height: float = 0.0  # the cube starts this high above the ground and is held there by the gripper
    cube_gravity: bool = True  # the soft cube has a weight ...
    gravity_on_step: int = 0  # ... switched on at this step
    gravity_scale: float = 1.0  # ... scaled by this factor


parser = argparse.ArgumentParser(description="Pick up a cube with a Franka that has soft (Newton VBD) gelpads.")
parser.add_argument(
    "--object", default="cube", choices=("cube", "peg"), help="peg: Factory 8 mm peg (cylinder d=8 mm, h=50 mm, 19 g)."
)
parser.add_argument(
    "--shape",
    default=None,
    help="Grasp this tactile test shape (e.g. obj_06_parallel_lines) instead of the cube. Implies --tactile.",
)
parser.add_argument(
    "--press",
    action="store_true",
    help="Press the tactile test shapes into the +y gelpad while the arm holds still. Implies --tactile.",
)
parser.add_argument("--cube_size", type=float, default=0.05, help="Edge length of the cube [m].")
parser.add_argument("--cube_mass", type=float, default=0.05, help="Mass of the cube [kg].")
parser.add_argument(
    "--soft_cube",
    action="store_true",
    help="Soft (VBD) cube instead of the rigid one. Experimental, slower than the rigid cube.",
)
parser.add_argument("--cube_youngs_modulus", type=float, default=0.1e6, help="Young's modulus of the soft cube [Pa].")
parser.add_argument("--friction", type=float, default=5.0, help="Friction coefficient of the gelpads and the object.")
parser.add_argument("--pad_youngs_modulus", type=float, default=0.15e6, help="Young's modulus of the gel [Pa].")
parser.add_argument(
    "--indentation",
    type=float,
    default=None,
    help="Commanded gel compression per pad at the grasp [m]. Default: 0.001, with --shape 0.0028 to show the relief.",
)
parser.add_argument(
    "--finger_speed",
    type=float,
    default=0.05,
    help="Speed limit of the finger command [m/s] (Franka hand: 0.05). Much faster tunnels the gels at 60 Hz.",
)
parser.add_argument(
    "--grip_feedback",
    type=float,
    default=1.0,
    help="Gain of the estimated pad->cube normal force which acts on the finger drives (1 = physical, 0 = off: nothing"
    " stops the fingers; toggle/scale in the GUI). Needs --coupler vbd.",
)
parser.add_argument(
    "--coupler",
    default="vbd",
    choices=("vbd", "proxy", "admm"),
    help="How the rigid cube meets the gels. vbd: the cube is a body of the soft solver, the robot only drives the pads"
    " (default). proxy / admm: the cube is simulated by MJWarp and coupled two-way. A soft cube uses proxy or admm.",
)
parser.add_argument(
    "--pinning",
    default="kinematic",
    choices=("kinematic", "admm"),
    help="kinematic: pinned gel nodes with kinematic targets; admm: ADMM attachments (needs --coupler admm).",
)
parser.add_argument(
    "--tactile",
    action="store_true",
    help="Simulate the GelSight Minis: depth of the deforming gelpads, ray cast (no Kit), and Taxim images of it.",
)
parser.add_argument(
    "--gel_mesh",
    default="uipc",
    choices=("uipc", "grid"),
    help="Tet mesh of the soft pads. uipc: mesh of uipc_gelpads.usd; grid: finer regular grid (cell_size_mm),"
    " slower and its free surface lags more when the arm moves.",
)
parser.add_argument("--log_grip", action="store_true", help="Print the estimated pad<->cube contact forces.")
parser.add_argument("--debug_vis", action="store_true", help="Show the simulation mesh of the soft pads.")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after N steps (0 = run until closed).")
parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE", help="Override fields of `Tuning`.")
add_launcher_args(parser)
args_cli = parser.parse_args()

TUNE = Tuning()
if args_cli.soft_cube:  # gel <-> cube is soft self-contact only, it does not hold with the rigid-cube values
    TUNE.substeps, TUNE.vbd_iterations = 10, 30
for item in args_cli.set:
    name, _, value = item.partition("=")
    if name not in {f.name for f in dataclasses.fields(Tuning)} or not value:
        parser.error(f"--set {item}: expected NAME=VALUE with NAME a field of Tuning")
    with contextlib.suppress(ValueError, SyntaxError):
        value = ast.literal_eval(value)  # plain words stay strings
    setattr(TUNE, name, value)

if args_cli.soft_cube and args_cli.coupler == "proxy":
    parser.error("--soft_cube works with --coupler vbd (default) or admm: there is no rigid cube to couple")
ONE_WAY = args_cli.coupler == "vbd"
"""No rigid-soft coupling: gels and cube are all in the VBD (soft) solver, the robot only drives the gels."""
CUBE_IN_VBD = ONE_WAY and not args_cli.soft_cube
"""The rigid cube is a body of the VBD solver."""
RENDER_EVERY = max(1, round(TUNE.physics_hz / 60))  # physics steps per rendered frame
if args_cli.object == "peg":
    args_cli.cube_size, args_cli.cube_mass = 0.008, 0.019  # width between the fingers, mass
OBJ_HEIGHT = 0.05 if args_cli.object == "peg" else args_cli.cube_size
OBJ_POS, OBJ_ROT = (0.5, 0.0), (0.0, 0.0, 0.0, 1.0)
OBJ_CENTER = (0.0, 0.0)
"""Offset (x, y) [m] of the object center from its body origin."""

SHAPES_DIR = Path(__file__).resolve().parents[3] / "source/tacex_assets/tacex_assets/data/Props/tactile_test_shapes"
SHAPES = sorted(SHAPES_DIR.glob("*.usd"))
if args_cli.shape or args_cli.press:
    if args_cli.soft_cube or args_cli.coupler != "vbd" or args_cli.object == "peg":
        parser.error("--shape and --press need the rigid object and --coupler vbd")
    args_cli.tactile = True
if args_cli.shape:
    if args_cli.shape not in [p.stem for p in SHAPES]:
        parser.error(f"--shape: expected one of {', '.join(p.stem for p in SHAPES)}")
    # 16 x 16 x 20 mm block, origin in the center of the relief face at +z: lay it down with the relief towards +y
    args_cli.cube_size, args_cli.cube_mass, OBJ_HEIGHT = 0.02, 0.02, 0.016
    OBJ_POS, OBJ_ROT = (0.5, 0.01), (-0.7071068, 0.0, 0.0, 0.7071068)
    OBJ_CENTER = (0.0, -0.01)

if args_cli.indentation is None:
    args_cli.indentation = 0.0028 if args_cli.shape else 0.001

PRESS_STEPS = 90  # steps per shape with --press
PRESS_DEPTH = 0.0012  # [m]

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

import traceback

import carb
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import numpy as np
import torch
from isaaclab.assets import AssetBaseCfg, DeformableObjectCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab_contrib.coupling import CouplerAdmmCfg, CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonSoftContactCfg,
    VBDSolverCfg,
)
from isaaclab_newton.sim.schemas import NewtonDeformableBodyPropertiesCfg
from isaaclab_newton.sim.spawners.materials import NewtonDeformableBodyMaterialCfg
from isaaclab_visualizers.kit import KitVisualizerCfg
from pxr import UsdPhysics
from tacex import TacExRobotCfg
from tacex_assets import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG

GEL_SIZE = (25.25e-3, 20.75e-3, 4e-3)
"""Gelpad size (x, y, thickness) [m] in the frame of the gelpad link (back face at z=0, gel surface at z=thickness)."""
GEL_CENTER_OFFSET = (-0.25e-3, 0.5e-3)
"""Center (x, y) of the gelpad mesh in the frame of the gelpad link [m]."""


GEL_RIM_DROP, GEL_RIM_WIDTH = 0.6e-3, 1.5e-3
"""Extra drop of the front surface at the very rim and the width of that rounded rim [m] (asset: 3.7 mm at 2.6 mm from the rim, 2.9 mm at the rim)."""
GEL_DOME_DROP = (0.5e-3, 0.6e-3)
"""Drop of the asset gelpad's front surface at the edge (x, y) relative to the 4 mm centre height (measured on physx_rigid_gelpads.usd:
the footprint is the full 25.3 x 20.8 mm, the front is a shallow dome 4.0 mm in the centre, 3.0-3.5 mm at the edges)."""


def gel_tet_mesh_usd(size=None, cell_mm=None, tag="gelpad") -> Path:
    """Writes the gelpad as regular tet grid (5 tets per cell, centered at the origin) to ``~/.cache/tacex``."""
    dims = GEL_SIZE if size is None else size
    cell = (TUNE.cell_size_mm if cell_mm is None else cell_mm) * 1e-3
    counts = [max(1, round(d / cell)) for d in dims]
    axes = [np.linspace(-d / 2, d / 2, n + 1) for d, n in zip(dims, counts)]
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    points = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    if size is None:  # gelpad only: shallow dome on the front surface like the asset
        u, v = points[:, 0] / (dims[0] / 2), points[:, 1] / (dims[1] / 2)
        top = dims[2] - GEL_DOME_DROP[0] * u**2 - GEL_DOME_DROP[1] * v**2
        edge = np.minimum(
            dims[0] / 2 - np.abs(points[:, 0]), dims[1] / 2 - np.abs(points[:, 1])
        )  # distance to the rim [m]
        top = top - GEL_RIM_DROP * np.clip(1.0 - edge / GEL_RIM_WIDTH, 0.0, 1.0) ** 2  # rim fillet
        points[:, 2] = (points[:, 2] + dims[2] / 2) * top / dims[2] - dims[2] / 2
        # rounded plan corners (radius 1.5 mm in the asset): pull the corner nodes onto the arc
        radius = 1.5e-3
        cx, cy = dims[0] / 2 - radius, dims[1] / 2 - radius
        ax_, ay_ = np.abs(points[:, 0]) - cx, np.abs(points[:, 1]) - cy
        dist = np.hypot(np.maximum(ax_, 0.0), np.maximum(ay_, 0.0))
        scale = np.where(dist > radius, radius / np.maximum(dist, 1e-12), 1.0)
        points[:, 0] = np.sign(points[:, 0]) * (cx + np.maximum(ax_, 0.0) * scale) * (ax_ > 0) + points[:, 0] * (
            ax_ <= 0
        )
        points[:, 1] = np.sign(points[:, 1]) * (cy + np.maximum(ay_, 0.0) * scale) * (ay_ > 0) + points[:, 1] * (
            ay_ <= 0
        )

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

    return write_tet_usd(f"{tag}_tet_{cell * 1e3:.2f}mm_dome3", points, tets)


def uipc_tet_mesh_usd() -> Path:
    """Writes the precomputed gelpad tet mesh of the UIPC asset, centered at the origin, to ``~/.cache/tacex``."""
    from pxr import Usd

    from tacex_assets import TACEX_ASSETS_DATA_DIR

    # left and right pad have the same mesh, its points are in the gelpad link frame
    path = f"{TACEX_ASSETS_DATA_DIR}/Robots/Franka/GelSight_Mini/Gripper/uipc_gelpads.usd"
    stage = Usd.Stage.Open(path)
    prim = stage.GetPrimAtPath("/panda/gsmini_gelpad_left/mesh")
    points = np.array(prim.GetAttribute("tet_points").Get(), dtype=np.float64)
    tets = np.array(prim.GetAttribute("tet_indices").Get()).reshape(-1, 4)
    points -= (points.min(axis=0) + points.max(axis=0)) / 2
    return write_tet_usd("gelpad_tet_uipc", points, tets)


def write_tet_usd(name: str, points: np.ndarray, tets: np.ndarray) -> Path:
    # imported after Kit started: an earlier import would load the pip USD libraries instead of Kit's
    from pxr import Gf, Usd, UsdGeom, Vt

    dst = Path.home() / ".cache/tacex/newton" / f"{name}.usda"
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


# link gsmini_gelpad_*: rigid gelpad is 25 x 21 x 4 mm, link z=0 is its back, +z points outwards
RIGID_PAD_THICKNESS = 0.004

E, NU = args_cli.pad_youngs_modulus, TUNE.poissons_ratio
# with ADMM the coupler handles rigid <-> soft contact; a soft cube touches the gels only through soft self-contact
NO_PENALTY_CONTACT = args_cli.coupler == "admm" and not args_cli.soft_cube
SOFT_KE = TUNE.soft_ke if TUNE.soft_ke is not None else (0.0 if NO_PENALTY_CONTACT else 1.0e4)


def soft_pad_cfg(name: str, usd_path: str) -> DeformableObjectCfg:
    return DeformableObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        # regular tet grid (TetWild crashes on this thin slab), see `gel_tet_mesh_usd`
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.02, 0.02, 0.02), roughness=0.6),
            deformable_props=NewtonDeformableBodyPropertiesCfg(),
            physics_material=NewtonDeformableBodyMaterialCfg(
                density=1100.0,
                k_mu=E / (2.0 * (1.0 + NU)),
                k_lambda=E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU)),
                particle_radius=5e-5,
            ),
        ),
        init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.0, 0.5, 0.1)),
        debug_vis=args_cli.debug_vis,
    )


def soft_cube_cfg(usd_path: str) -> DeformableObjectCfg:
    e = args_cli.cube_youngs_modulus
    volume = args_cli.cube_size**3
    return DeformableObjectCfg(
        prim_path="{ENV_REGEX_NS}/softcube",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            deformable_props=NewtonDeformableBodyPropertiesCfg(),
            physics_material=NewtonDeformableBodyMaterialCfg(
                density=args_cli.cube_mass / volume,
                k_mu=e / (2.0 * (1.0 + NU)),
                k_lambda=e * NU / ((1.0 + NU) * (1.0 - 2.0 * NU)),
                particle_radius=TUNE.self_contact_radius / 2,
            ),
        ),
        init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.5, 0.0, args_cli.cube_size / 2 + 0.01 + TUNE.air_height)),
        debug_vis=args_cli.debug_vis,
    )


class SoftCubeView:
    """Gives the soft cube the (small) part of the RigidObject interface used by this script."""

    def __init__(self, obj, env_origins):
        self.obj, self.origins = obj, env_origins
        init = obj.data.default_nodal_state_w.torch[..., :3]
        self._root = init.mean(dim=1) - env_origins
        view = self

        class _Data:
            class _T:
                def __init__(self, fn):
                    self.fn = fn

                @property
                def torch(self):
                    return self.fn()

            default_root_pose = _T(
                lambda: torch.cat(
                    [view._root, torch.tensor([[1.0, 0, 0, 0]], device=view._root.device).expand(len(view._root), 4)],
                    -1,
                )
            )
            root_link_pos_w = _T(lambda: view.obj.data.nodal_pos_w.torch[..., :3].mean(dim=1))

        self.data = _Data()


CASE_BOX = ((0.0, 0.0, 12.1e-3), (16.0e-3, 14.4e-3, 12.1e-3))
"""Center and half extents of the GelSight Mini case in the case link frame (bounding box of the USD case mesh)."""


_CASE_MESHES: dict = {}
ROBOT_USD = None
"""Robot USD path, set in `main`."""


def case_visual_mesh(side):
    """Full-resolution case mesh of the robot USD as a Newton mesh (Newton only keeps a 64 vertex hull of the collider)."""
    if side not in _CASE_MESHES:
        import newton
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(ROBOT_USD)
        prim = stage.GetPrimAtPath(f"/panda/gelsight_mini_case_{side}/case/mesh")
        mesh = None
        if prim.IsValid():
            m = UsdGeom.Mesh(prim)
            points = np.array(m.GetPointsAttr().Get(), dtype=np.float32)
            counts = np.array(m.GetFaceVertexCountsAttr().Get())
            idx = np.array(m.GetFaceVertexIndicesAttr().Get())
            tris, k = [], 0
            for c in counts:
                for j in range(1, c - 1):
                    tris.append((idx[k], idx[k + j], idx[k + j + 1]))
                k += c
            mesh = newton.Mesh(points, np.array(tris, dtype=np.int32).reshape(-1))
        _CASE_MESHES[side] = mesh
    return _CASE_MESHES[side]


def replace_case_hulls_by_boxes(builder):
    """Newton reduces the 54k vertex case mesh to a rounded 64 vertex convex hull: use its bounding box instead."""
    import newton
    import warp as wp

    n = 0
    for i, label in enumerate(list(builder.shape_label)):
        if "/gelsight_mini_case_" in label and label.endswith("/case/mesh"):
            xf = builder.shape_transform[i]
            body = builder.shape_body[i]
            cfg = newton.ModelBuilder.ShapeConfig(
                mu=builder.shape_material_mu[i], ke=builder.shape_material_ke[i], kd=builder.shape_material_kd[i]
            )
            center = wp.transform_point(xf, wp.vec3(*CASE_BOX[0]))
            builder.add_shape_box(
                body,
                xform=wp.transform(center, wp.transform_get_rotation(xf)),
                hx=CASE_BOX[1][0],
                hy=CASE_BOX[1][1],
                hz=CASE_BOX[1][2],
                cfg=cfg,
                label=label[: -len("mesh")] + "box",
            )
            builder.shape_flags[i] = 0  # old hull: not drawn, no collisions
            builder.shape_flags[
                builder.shape_count - 1
            ] &= ~1  # box: collision only, the real case mesh is drawn instead
            side = "left" if "case_left" in label else "right"
            mesh = case_visual_mesh(side)
            if mesh is not None:
                vis = builder.add_shape_mesh(
                    body,
                    xform=xf,
                    mesh=mesh,
                    cfg=newton.ModelBuilder.ShapeConfig(),
                    color=(0.92, 0.92, 0.94),
                    label=label[: -len("mesh")] + "visual",
                )
                builder.shape_flags[vis] = 1  # visible only
            n += 1
    print(f"[INFO] replaced {n} case convex hulls by boxes")


def disable_rigid_gelpad_shapes(builder):
    """Newton ignores ``collisionEnabled=False`` of the USD gelpad meshes: switch the rigid gelpad shapes off here."""
    import newton

    off = ~(int(newton.ShapeFlags.COLLIDE_SHAPES) | int(newton.ShapeFlags.COLLIDE_PARTICLES))
    n = 0
    for i, label in enumerate(builder.shape_label):
        if "/gsmini_gelpad_" in label and label.endswith("/mesh"):
            builder.shape_flags[i] &= off
            n += 1
    print(f"[INFO] disabled {n} rigid gelpad collision shapes")
    replace_case_hulls_by_boxes(builder)


def add_gel_attachments(builder):
    """ADMM attachments of the pad back faces to the gelpad links (as ``example_mujoco_vbd_admm_solver`` of Newton)."""
    import re

    from newton.solvers.experimental.coupled import SolverCoupledADMM

    for label, start, end in zip(builder._soft_label, builder._soft_particle_start, builder._soft_particle_end):
        match = re.fullmatch(r"(.*)/pad_(left|right)", label)
        if match is None:
            continue
        env_path, side = match.groups()
        body = next(i for i, l in enumerate(builder.body_label) if l == f"{env_path}/Robot/gsmini_gelpad_{side}")
        rest = np.array(builder.particle_q[start:end], dtype=np.float64)
        origin = (rest.min(axis=0) + rest.max(axis=0)) / 2  # not the node mean: the mesh can be unstructured
        origin[2] = rest[:, 2].min()
        local = rest - origin + np.array([*GEL_CENTER_OFFSET, 0.0])
        back = np.nonzero(local[:, 2] < 1e-4)[0]
        for i in back:
            SolverCoupledADMM.add_body_particle_attachment(
                builder, body, start + int(i), body_point=tuple(local[i]), stiffness=TUNE.attach_stiffness
            )
        print(f"[INFO] {label}: {len(back)} ADMM attachments to body {body}")


CUBE_PARTICLES: list = []
GRAVITY = None  # wp.array([g]) read inside the (graph captured) step; switched on in `_apply_action`


def register_gel_gravity_counter():
    """Cancel gravity on all VBD particles (gels must not sag: VBD is under-converged, ~13 N false load per pad).

    Like the UIPC objects with gravity off: external force -m*g. The soft cube re-adds its weight in
    `register_cube_gravity`, rigid bodies keep the model gravity (robot links use gravcomp).
    """
    import warp as wp
    from isaaclab_newton.physics import NewtonManager

    @wp.kernel
    def cancel(particle_f: wp.array(dtype=wp.vec3), particle_mass: wp.array(dtype=float)):
        i = wp.tid()
        particle_f[i] = particle_f[i] + wp.vec3(0.0, 0.0, 9.81 * particle_mass[i])

    model = NewtonManager.get_model()
    NewtonManager.register_state_force_callback(
        lambda state: wp.launch(
            cancel, dim=model.particle_count, inputs=[state.particle_f, model.particle_mass], device=model.device
        )
    )


def register_cube_gravity():
    """Weight of the soft cube: re-adds -m*g on its particles, which `register_gel_gravity_counter` cancelled."""
    import warp as wp
    from isaaclab_newton.physics import NewtonManager

    global GRAVITY
    GRAVITY = wp.zeros(1, dtype=float, device=NewtonManager.get_model().device)

    @wp.kernel
    def add_weight(
        particle_f: wp.array(dtype=wp.vec3),
        particle_mass: wp.array(dtype=float),
        start: int,
        scale: wp.array(dtype=float),
    ):
        i = wp.tid() + start
        particle_f[i] = particle_f[i] + wp.vec3(0.0, 0.0, -scale[0] * particle_mass[i])

    model = NewtonManager.get_model()

    def callback(state):
        for start, end in CUBE_PARTICLES:
            wp.launch(
                add_weight,
                dim=end - start,
                inputs=[state.particle_f, model.particle_mass, start, GRAVITY],
                device=model.device,
            )

    NewtonManager.register_state_force_callback(callback)


def install_dst_body_force_hook():
    """Newton feeds global ``body_f`` only to *source* entries of a proxy; forward it to the entries that own the cube."""
    from newton._src.solvers.coupled.solver_coupled_proxy import SolverCoupledProxy

    orig = SolverCoupledProxy._step_proxy

    def patched(self, state_in, control, contacts, dt, iteration_restart=False):
        srcs = {k[0] for k in self._proxy_groups}
        for name, entry in self._entries.items():
            if name not in srcs and entry.has_body_force_input and entry.body_indices.shape[0] > 0:
                self._set_body_force_input(entry, state_in.body_f, dt=dt)
        out = orig(self, state_in, control, contacts, dt, iteration_restart)
        return out

    SolverCoupledProxy._step_proxy = patched


import warp as wp

OBJECT_LABEL = "/cube"  # bodies of the VBD entry that count as the grasped object (cube and peg are both called cube)
GRIP = {
    "force": None,
    "wrench": None,
}  # latest estimate [N]: (+y pad, -y pad) normal force on the cube, #contacts, #edge/face records


@wp.kernel
def _grip_force_kernel(
    count: wp.array(dtype=int),
    indices: wp.array(dtype=wp.vec3i),
    shape: wp.array(dtype=int),
    body_pos: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    ke: wp.array(dtype=float),
    default_ke: float,
    pq: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    shape_body: wp.array(dtype=int),
    shape_margin: wp.array(dtype=float),
    body_q: wp.array(dtype=wp.transform),
    cube_body: int,
    out: wp.array(dtype=float),
):
    i = wp.tid()
    if i == 0:
        wp.atomic_add(out, 3, 1.0)  # substeps accumulated in out (in the graph: Python counters do not run)
    if i >= count[0]:
        return
    ids = indices[i]
    sh = shape[i]
    if sh < 0:
        return
    b = shape_body[sh]
    if ids[1] >= 0:  # edge / face record: not evaluated
        wp.atomic_add(out, 4, 1.0)
        return
    if b != cube_body:
        return
    p = ids[0]
    bx = wp.transform_point(body_q[b], body_pos[i])
    n = normal[i]
    pen = -(wp.dot(n, pq[p] - bx) - radius[p] - shape_margin[sh])
    if pen > 0.0:
        k = ke[i]
        if k <= 0.0:
            k = default_ke
        f = k * pen  # force magnitude on the cube along -n (n points shape -> particle)
        pw = pq[p]
        if n[1] > 0.0:
            wp.atomic_add(out, 0, f)
            for a in range(3):
                wp.atomic_add(out, 5 + a, f * pw[a])  # force weighted contact position
        else:
            wp.atomic_add(out, 1, f)
            for a in range(3):
                wp.atomic_add(out, 8 + a, f * pw[a])
        wp.atomic_add(out, 2, 1.0)


@wp.kernel
def _object_momentum_kernel(
    body_ids: wp.array(dtype=int),
    body_mass: wp.array(dtype=float),
    qd_in: wp.array(dtype=wp.spatial_vector),
    qd_out: wp.array(dtype=wp.spatial_vector),
    body_f: wp.array(dtype=wp.spatial_vector),
    has_body_f: int,
    gravity: wp.vec3,
    dt: float,
    body_q: wp.array(dtype=wp.transform),
    body_com: wp.array(dtype=wp.vec3),
    body_inertia: wp.array(dtype=wp.mat33),
    acc: wp.array(dtype=float),
):
    """Net contact force on an object from momentum balance: F = m dv/dt - F_external - m g (friction + normal + weight reaction)."""
    k = wp.tid()
    b = body_ids[k]
    m = body_mass[b]
    dv = (wp.spatial_top(qd_out[b]) - wp.spatial_top(qd_in[b])) / dt
    f = m * dv - m * gravity
    if has_body_f != 0:
        f = f - wp.spatial_top(body_f[b])
    # torque about the COM: I dw/dt + w x (I w) - external torque (world frame)
    rot = wp.quat_to_matrix(wp.transform_get_rotation(body_q[b]))
    inertia = rot * body_inertia[b] * wp.transpose(rot)
    w0 = wp.spatial_bottom(qd_in[b])
    w1 = wp.spatial_bottom(qd_out[b])
    tau = inertia * (w1 - w0) / dt + wp.cross(w1, inertia * w1)
    if has_body_f != 0:
        tau = tau - wp.spatial_bottom(body_f[b])
    com = wp.transform_point(body_q[b], body_com[b])
    for a in range(3):
        wp.atomic_add(acc, a, f[a])
        wp.atomic_add(acc, 4 + a, tau[a])
        wp.atomic_add(acc, 7 + a, com[a])
    if k == 0:
        wp.atomic_add(acc, 3, 1.0)


def _object_wrench_harvest(solver, m, state_in, state_out, contacts, dt, buf):
    """Net contact force on the object bodies (label contains OBJECT_LABEL) by momentum balance, averaged over the substeps
    of one env step. The contact forces of VBD cannot be re-evaluated after the solve: friction is a stiff penalty
    (mu*N/eps_u ~ 2e6 N/m here), so micron-level convergence errors give +-100 N."""
    if "ids" not in buf:
        ids = [i for i, label in enumerate(m.body_label) if OBJECT_LABEL in label]
        buf["ids"] = wp.array(ids, dtype=int, device=m.device)
        buf["acc"] = wp.zeros(10, dtype=float, device=m.device)
    wp.launch(
        _object_momentum_kernel,
        dim=len(buf["ids"]),
        inputs=[
            buf["ids"],
            m.body_mass,
            state_in.body_qd,
            state_out.body_qd,
            state_in.body_f,
            int(state_in.body_f is not None),
            wp.vec3(0.0, 0.0, -9.81),
            float(dt),
            state_out.body_q,
            m.body_com,
            m.body_inertia,
            buf["acc"],
        ],
        device=m.device,
    )
    GRIP["wrench"] = buf["acc"]


def install_grip_estimator():
    """Wrap SolverVBD.step: after each substep, estimate the pad->cube normal force from the penalty contacts."""
    from newton._src.solvers.vbd.solver_vbd import SolverVBD

    orig = SolverVBD.step
    buf = {}

    def patched(self, state_in, state_out, control, contacts, dt):
        orig(self, state_in, state_out, control, contacts, dt)
        if contacts is None or contacts.soft_contact_max == 0 or self.model.body_count == 0:
            return
        m = self.model
        if "cube" not in buf:
            buf["cube"] = next((i for i, l in enumerate(m.body_label) if "/cube" in l), -1)
            buf["out"] = wp.zeros(11, dtype=float, device=m.device)
        if buf["cube"] < 0:
            return
        wp.launch(
            _grip_force_kernel,
            dim=contacts.soft_contact_max,
            inputs=[
                contacts.soft_contact_count,
                contacts.soft_contact_indices,
                contacts.soft_contact_shape,
                contacts.soft_contact_body_pos,
                contacts.soft_contact_normal,
                self.body_particle_contact_penalty_k,
                float(m.soft_contact_ke),
                state_out.particle_q,
                m.particle_radius,
                m.shape_body,
                m.shape_margin,
                state_out.body_q,
                buf["cube"],
                buf["out"],
            ],
            device=m.device,
        )
        GRIP["force"] = buf["out"]
        _object_wrench_harvest(self, m, state_in, state_out, contacts, dt, buf)

    SolverVBD.step = patched


def install_attachment_hook():
    from isaaclab_contrib.coupling.coupler import NewtonCouplerManager

    original = NewtonCouplerManager._prepare_builder_for_finalize.__func__

    def prepare(cls, builder):
        original(cls, builder)
        disable_rigid_gelpad_shapes(builder)
        if not args_cli.soft_cube:  # black gel like the sensor asset (all soft surfaces are gelpads)
            builder.tri_color = [(0.03, 0.03, 0.03)] * len(builder.tri_color)
        if args_cli.pinning == "admm":
            add_gel_attachments(builder)
        for label, start, end in zip(builder._soft_label, builder._soft_particle_start, builder._soft_particle_end):
            if label.endswith("/softcube"):
                CUBE_PARTICLES.append((start, end))

    NewtonCouplerManager._prepare_builder_for_finalize = classmethod(prepare)


def make_coupler_cfg():
    entries = [
        CouplerEntryCfg(
            name="rigid",
            solver_cfg=MJWarpSolverCfg(cone="elliptic", impratio=10.0, ls_iterations=50, integrator="implicitfast"),
            bodies=[r"/World/envs/env_[^/]+/Robot"]
            if (args_cli.soft_cube or ONE_WAY)
            else [r"/World/envs/env_[^/]+/(Robot|cube)"],
            include_static_shapes=not ONE_WAY,  # ground: the cube rests on it
        ),
        CouplerEntryCfg(
            name="soft",
            solver_cfg=VBDSolverCfg(
                iterations=TUNE.vbd_iterations,
                rigid_body_particle_contact_buffer_size=TUNE.contact_buffer,
                particle_enable_self_contact=args_cli.soft_cube,
                particle_self_contact_radius=TUNE.self_contact_radius,
                particle_self_contact_margin=TUNE.self_contact_margin,
                particle_rest_shape_contact_exclusion_radius=TUNE.self_contact_exclusion,
                rigid_compliant_alm=True if CUBE_IN_VBD else (TUNE.rigid_alm if args_cli.coupler == "admm" else None),
            ),
            all_particles=True,
            bodies=[r"/World/envs/env_[^/]+/cube.*"] if CUBE_IN_VBD else [],
            include_static_shapes=ONE_WAY,
        ),
    ]
    if ONE_WAY:
        # one-way: the sensor case bodies are proxies in the VBD entry (nothing flows back to the robot)
        return CouplerProxyCfg(
            entries=entries,
            proxies=[
                CouplerProxyMappingCfg(
                    source="rigid",
                    destination="soft",
                    bodies=[r"/World/envs/env_[^/]+/Robot/gelsight_mini_case_(left|right)"],
                    mode="lagged",
                    proxy_relaxation=TUNE.case_feedback,
                    collide_interval=1,
                    collision_pipeline=NewtonCollisionPipelineCfg(),
                )
            ],
            iterations=1,
        )
    if args_cli.coupler == "admm":
        return CouplerAdmmCfg(
            entries=entries,
            contact_pairs=[("rigid", "soft")],
            iterations=TUNE.admm_iterations,
            rho=TUNE.admm_rho,
            gamma=TUNE.admm_gamma,
            baumgarte=TUNE.admm_baumgarte,
        )
    return CouplerProxyCfg(
        entries=entries,
        proxies=[
            CouplerProxyMappingCfg(
                source="rigid",
                destination="soft",
                bodies=[r"/World/envs/env_[^/]+/cube"],
                mode=TUNE.proxy_mode,
                mass_scale=TUNE.proxy_mass_scale,
                proxy_relaxation=TUNE.proxy_relaxation,
                proxy_relaxation_mode=TUNE.relaxation_mode,
                proxy_relaxation_min=TUNE.relaxation_min,
                collide_interval=1,
                collision_pipeline=NewtonCollisionPipelineCfg(enable_rigid_soft_full_surface_contact=True),
            )
        ],
        iterations=1,
    )


@configclass
class SoftPickUpSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2000)
    )


OBJECT_KW = dict(
    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    mass_props=sim_utils.MassPropertiesCfg(mass=args_cli.cube_mass),
    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
    physics_material=sim_utils.RigidBodyMaterialCfg(
        static_friction=args_cli.friction, dynamic_friction=args_cli.friction
    ),
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.1)),
)


@configclass
class SoftPickUpEnvCfg(DirectRLEnvCfg):
    viewer: ViewerCfg = ViewerCfg(eye=(0.9, 0.5, 0.3), lookat=(0.5, 0.0, 0.1))
    decimation = 1
    sim: SimulationCfg = SimulationCfg(
        dt=1 / TUNE.physics_hz,
        default_visualizer_cfg=KitVisualizerCfg(eye=(1.05, 0.0, 0.12), lookat=(0.5, 0.0, 0.09)),
        render_interval=RENDER_EVERY,
        gravity=(0.0, 0.0, -9.81),  # robot links are compensated with gravcomp, gels with a counter force
        physics=NewtonCfg(
            solver_cfg=make_coupler_cfg(),
            soft_contact_cfg=NewtonSoftContactCfg(
                soft_contact_ke=SOFT_KE,
                soft_contact_kd=TUNE.soft_kd
                if TUNE.soft_kd is not None
                else (0.0 if NO_PENALTY_CONTACT else 1.0e-3),
                soft_contact_mu=args_cli.friction,
            ),
            num_substeps=TUNE.substeps,
        ),
    )
    scene: SoftPickUpSceneCfg = SoftPickUpSceneCfg(num_envs=1, env_spacing=1.5, replicate_physics=True)

    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*OBJ_POS, OBJ_HEIGHT / 2 + TUNE.air_height), rot=OBJ_ROT),
        spawn=(
            sim_utils.UsdFileCfg(
                usd_path=str(SHAPES_DIR / f"{args_cli.shape}.usd"),
                **{k: v for k, v in OBJECT_KW.items() if k != "visual_material"},
            )
            if args_cli.shape
            else sim_utils.UsdFileCfg(
                usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_peg_8mm.usd",
                **{k: v for k, v in OBJECT_KW.items() if k != "visual_material"},
            )
            if args_cli.object == "peg"
            else sim_utils.CuboidCfg(size=(args_cli.cube_size,) * 3, **OBJECT_KW)
        ),
    )
    robot: TacExRobotCfg = TacExRobotCfg.from_articulation_cfg(
        FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG,
        ik_body_name="TCP",
        prim_path="{ENV_REGEX_NS}/Robot",
    )
    episode_length_s = 0
    action_space = 0
    observation_space = 0
    state_space = 0


class SoftPickUpEnv(DirectRLEnv):
    cfg: SoftPickUpEnvCfg

    def __init__(self, cfg: SoftPickUpEnvCfg, **kwargs):
        gel_usd = str(uipc_tet_mesh_usd() if args_cli.gel_mesh == "uipc" else gel_tet_mesh_usd())
        # "Show Gelpads" of --viz newton_gl. A soft cube is hidden together with the soft pads, so then they start shown
        cfg.robot.newton_gelpad_checkbox = args_cli.soft_cube
        cfg.scene.robot = cfg.robot
        if args_cli.press:
            for i, path in enumerate(SHAPES):
                setattr(
                    cfg.scene,
                    f"cube_{i:02d}",
                    RigidObjectCfg(
                        prim_path="{ENV_REGEX_NS}/" + f"cube_{i:02d}",
                        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.2, -0.33 + 0.03 * i, 0.02)),
                        spawn=sim_utils.UsdFileCfg(
                            usd_path=str(path), rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)
                        ),
                    ),
                )
        if args_cli.soft_cube:
            cfg.scene.softcube = soft_cube_cfg(
                str(gel_tet_mesh_usd(size=(args_cli.cube_size,) * 3, cell_mm=TUNE.cube_cell_mm, tag="cube"))
            )
        elif not args_cli.press:
            cfg.scene.cube = cfg.cube
        cfg.scene.pad_left = soft_pad_cfg("pad_left", gel_usd)
        cfg.scene.pad_right = soft_pad_cfg("pad_right", gel_usd)
        # Newton ignores `disable_gravity` on the robot links: compensate their weight in MuJoCo instead
        from isaaclab_newton.sim.schemas import MujocoRigidBodyPropertiesCfg

        rp = cfg.robot.spawn.rigid_props
        mj_rp = MujocoRigidBodyPropertiesCfg()
        for fld in dataclasses.fields(rp):
            if hasattr(mj_rp, fld.name):
                setattr(mj_rp, fld.name, getattr(rp, fld.name))
        mj_rp.gravcomp = 1.0
        cfg.robot.spawn.rigid_props = mj_rp
        super().__init__(cfg, **kwargs)
        self.robot = self.scene["robot"]
        if args_cli.press:
            self.indenters = [self.scene[f"cube_{i:02d}"] for i in range(len(SHAPES))]
            self.cube = self.indenters[0]
        elif args_cli.soft_cube:
            self.cube = SoftCubeView(self.scene["softcube"], self.scene.env_origins)
        else:
            self.cube = self.scene["cube"]
        self.pads = {"left": self.scene["pad_left"], "right": self.scene["pad_right"]}
        self.pad_body_ids = {s: self.robot.find_bodies(f"gsmini_gelpad_{s}")[0][0] for s in self.pads}
        self.finger_ids = self.robot.find_joints("panda_finger.*")[0]
        self.ee_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.device)
        self.phase_name = "approach"
        self.t0 = 0  # step at which the scripted sequence (re)starts
        self.manual_finger = None  # [m] per finger; set by the UI slider, None = scripted
        self.sync_controls = lambda: None  # keeps the Kit slider at the scripted command
        self.regrasp_request = False
        self.fb_gain = args_cli.grip_feedback  # gain of the grip force feedback (GUI slider); 0 = off
        self.fb_enabled = args_cli.grip_feedback > 0.0  # GUI checkbox
        self.fb_tangential = TUNE.fb_tangential
        self.fb_torque = TUNE.fb_torque
        self.fb_torque_vec = (0.0, 0.0, 0.0)
        self.fb_torque_applied = (0.0, 0.0, 0.0)
        self.fb_lever = (0.0, 0.0, 0.0)
        self.grip = np.zeros(11)  # soft contact estimate of the last step, see `_grip_force_kernel`
        hand = cfg.robot.actuators["panda_hand"]
        self.finger_kp, self.finger_kd = hand.stiffness, hand.damping
        self.finger_cmd = 0.04  # [m] per finger
        self.fb_ramp = 0.0  # 0..1, fades the feedback in/out over ~0.5 s
        self.fb_tangent_force_raw = (0.0, 0.0, 0.0)
        self.fb_tangent_force = (0.0, 0.0, 0.0)  # reaction of the object on the pads, total [N] (x, y, z)
        self.fb_force = (0.0, 0.0)  # currently applied normal force on the (+y, -y) pad link [N]
        self.target_xy = None  # cube position the arm goes to after a regrasp request
        self.step_count = 0
        self.pad_local: dict[str, torch.Tensor] = {}
        self.pad_back: dict[str, torch.Tensor] = {}

    def _setup_scene(self):
        """The soft pads replace the rigid gelpad colliders (USD edit, before the Newton model is built)."""
        stage = self.sim.stage
        for env_prim in stage.GetPrimAtPath("/World/envs").GetChildren():
            for side in ("left", "right"):
                mesh = stage.GetPrimAtPath(f"{env_prim.GetPath()}/Robot/gsmini_gelpad_{side}/mesh")
                UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Set(False)
        self.tactile = {}
        if args_cli.tactile:
            self._add_tactile_sensors()

    def _add_tactile_sensors(self):
        from tacex import GelSightSensor

        from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG

        for side in ("left", "right"):
            camera = GELSIGHT_MINI_TAXIM_CFG.sensor_camera_cfg.replace(
                resolution=(320, 240), clipping_range_m=(0.020, 0.034), raycast_surface="soft_gelpad"
            )
            cfg = GELSIGHT_MINI_TAXIM_CFG.replace(
                prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_" + side,
                sensor_camera_cfg=camera,
                data_types=["tactile_rgb"],
                debug_vis=True,
                update_period=0.0,
            )
            self.tactile[side] = self.scene.sensors[f"gsmini_{side}"] = GelSightSensor(cfg)

    # MARK: gelpad pinning

    def setup_pads(self):
        """Rest nodes in the gelpad link frame, the pinned back face, and the pin in the VBD entry of the coupler."""
        import warp as wp
        from isaaclab_newton.physics import NewtonManager

        offset = torch.tensor([*GEL_CENTER_OFFSET, 0.0], device=self.device)
        self.targets = {}
        for s, pad in self.pads.items():
            rest_w = pad.data.default_nodal_state_w.torch[..., :3].clone()
            low, high = rest_w.amin(dim=1), rest_w.amax(dim=1)
            # center of the bounding box, not the node mean: the mesh can be unstructured
            origin = torch.cat([(low[:, :2] + high[:, :2]) / 2, low[:, 2:]], dim=1)[:, None]
            self.pad_local[s] = rest_w - origin + offset
            self.pad_back[s] = self.pad_local[s][..., 2] < 1e-4
            self.targets[s] = pad.data.nodal_kinematic_target.torch.clone()
            self.targets[s][..., 3] = torch.where(self.pad_back[s], 0.0, 1.0)  # 0: kinematic, 1: free
            print(
                f"[INFO] {s} pad: {self.pad_local[s].shape[1]} nodes, {int(self.pad_back[s][0].sum())} pinned (back face)"
            )

        # The coupled solver steps VBD on its own model view, whose masses and flags are copies of the model's:
        # make the pinned nodes kinematic there as well (the set never changes, so once).
        # ADMM reads Model.particle_mu (not soft_contact_mu, which Isaac Lab sets): friction = sqrt(shape_mu * particle_mu).
        NewtonManager.get_model().particle_mu = float(args_cli.friction)
        if args_cli.pinning != "kinematic":
            return
        soft = NewtonManager._solver._entries["soft"]
        for s, pad in self.pads.items():
            offsets = wp.to_torch(pad._particle_offsets).long()
            pinned = (offsets[:, None] + self.pad_back[s].nonzero()[:, 1].view(offsets.shape[0], -1)).flatten()
            local = wp.to_torch(soft.particle_global_to_local).long()[pinned]
            wp.to_torch(soft.view.particle_inv_mass)[local] = 0.0
            wp.to_torch(soft.view.particle_flags)[local] = 0

    def pad_targets(self, s: str, dt: float = 0.0) -> torch.Tensor:
        """Nodes in world frame. With ``dt`` the pose is predicted for the end of the next step (targets stay fixed
        during a step, so pinning to the current pose lets the gel lag behind the sensor case)."""
        link_id = self.pad_body_ids[s]
        link_pose = self.robot.data.body_link_pose_w.torch[:, link_id]
        pos = link_pose[:, None, :3]
        n = self.pad_local[s].shape[1]
        points = math_utils.quat_apply(link_pose[:, None, 3:].expand(-1, n, -1), self.pad_local[s]) + pos
        if dt > 0.0:
            vel = self.robot.data.body_link_vel_w.torch[:, link_id]
            lin, ang = vel[:, None, :3], vel[:, None, 3:]
            points = points + dt * (lin + torch.cross(ang.expand_as(points), points - pos, dim=-1))
        return points

    def place_pads(self):
        for s, pad in self.pads.items():
            state = pad.data.default_nodal_state_w.torch.clone()
            state[..., :3] = self.pad_targets(s)
            state[..., 3:] = 0.0
            pad.write_nodal_state_to_sim_index(state)

    def restart(self):
        """Puts the scene back to its initial state ("Reset Episode" button of the viewer)."""
        self.reset()  # robot, rigid cube and applied wrenches; step_count = 0 places the pads again
        self.t0 = 0
        self.phase_name = "approach"
        self.target_xy, self.manual_finger, self.regrasp_request = None, None, False
        self.finger_cmd, self.fb_ramp = 0.04, 0.0
        self.fb_force = (0.0, 0.0)
        self.fb_tangent_force = self.fb_tangent_force_raw = (0.0, 0.0, 0.0)
        self.fb_torque_vec = self.fb_torque_applied = self.fb_lever = (0.0, 0.0, 0.0)
        self.grip = np.zeros(11)
        for buf in GRIP.values():
            if buf is not None:
                buf.zero_()
        # the grip feedback changes the finger drives while in contact
        self.robot.write_joint_stiffness_to_sim_index(stiffness=self.finger_kp, joint_ids=self.finger_ids)
        self.robot.write_joint_damping_to_sim_index(damping=self.finger_kd, joint_ids=self.finger_ids)
        if args_cli.soft_cube:
            cube = self.cube.obj
            cube.write_nodal_state_to_sim_index(cube.data.default_nodal_state_w.torch.clone())
            if GRAVITY is not None:
                GRAVITY.zero_()

    # MARK: scripted pick up

    def _targets(self):
        """Returns (ee pos in robot frame, finger target) for the current step."""
        cube_pos = self.cube.data.default_root_pose.torch[:, :3] + self.scene.env_origins
        base = self.robot.data.root_link_pos_w.torch
        z_grasp = self.cfg.cube.init_state.pos[2] + 0.005
        t = (self.step_count - self.t0) * self.physics_dt * 60  # phase durations are in 1/60 s
        t_descend, t_close, t_lift = 60, 150, 180
        if t < t_descend:
            self.phase_name, z, finger = "approach", z_grasp + 0.12, 0.04
        elif t < t_descend + 30:
            self.phase_name, z, finger = "descend", z_grasp, 0.04
        elif t < t_lift:
            # pad front touches the cube at q = cube_size / 2 + 0.3 mm (link y = q + 4.3 mm, front is 4 mm ahead)
            q_grasp = args_cli.cube_size / 2 + 0.0003 - args_cli.indentation
            alpha = min(1.0, max(0.0, (t - t_descend - 30) / (t_close - t_descend - 30)))
            # ease out: fast while open, slow at first contact (a constant speed makes the grasp bounce)
            alpha = 1.0 - (1.0 - alpha) ** 3
            self.phase_name, z, finger = "close", z_grasp, 0.04 + alpha * (q_grasp - 0.04)
        else:
            self.phase_name = "lift"
            z, finger = (
                z_grasp + min(0.15, 0.15 * (t - t_lift) / 60),
                args_cli.cube_size / 2 + 0.0003 - args_cli.indentation,
            )
        goal = cube_pos.clone()
        goal[:, :2] += torch.tensor(OBJ_CENTER, device=self.device)
        if args_cli.press:  # hold still, the pads far from the ground and the parked shapes
            self.phase_name, z, finger = "press", 0.2, 0.04
        if self.target_xy is not None:
            goal[:, :2] = self.target_xy
        goal[:, 2] = z
        return goal - base, finger

    def cube_position(self):
        """Current cube position [m] (the Isaac Lab cube view is stale when the VBD entry owns the cube)."""
        if CUBE_IN_VBD:
            from isaaclab_newton.physics import NewtonManager as NM

            ci = [i for i, l in enumerate(NM.get_model().body_label) if "/cube" in l][0]
            return torch.tensor(NM.get_state_0().body_q.numpy()[ci, :3], device=self.device)
        return self.cube.data.root_link_pos_w.torch[0]

    def _pre_physics_step(self, actions):
        if self.regrasp_request:  # restart the pick sequence above wherever the cube is now
            self.regrasp_request = False
            self.manual_finger = None
            self.target_xy = self.cube_position()[:2] + torch.tensor(OBJ_CENTER, device=self.device)
            self.t0 = self.step_count
        # after a regrasp request the dropped object still moves: follow it until the arm descends
        if self.target_xy is not None and (self.step_count - self.t0) * self.physics_dt < 1.0:
            self.target_xy = self.cube_position()[:2] + torch.tensor(OBJ_CENTER, device=self.device)
        ee_pos, finger = self._targets()
        if self.manual_finger is not None:
            finger = self.manual_finger
        max_step = args_cli.finger_speed * self.physics_dt
        finger = self.finger_cmd = min(self.finger_cmd + max_step, max(self.finger_cmd - max_step, finger))
        self.robot.set_ee_pose_target(ee_pos, self.ee_quat)
        self.robot.set_joint_position_target_index(
            target=torch.full((self.num_envs, 2), finger, device=self.device), joint_ids=self.finger_ids
        )

    def _apply_action(self):
        if args_cli.soft_cube and GRAVITY is not None and self.step_count == TUNE.gravity_on_step:
            GRAVITY.fill_(9.81 * TUNE.gravity_scale)
        if self.step_count == 0:
            self.place_pads()
        if args_cli.pinning == "kinematic":
            for s, pad in self.pads.items():
                self.targets[s][..., :3] = self.pad_targets(s, dt=self.physics_dt)
                pad.write_nodal_kinematic_target_to_sim_index(self.targets[s])
        if args_cli.press:
            self.press_shapes()
        self.apply_grip_feedback()
        self.step_count += 1

    def press_shapes(self):
        """Moves one shape after the other into the +y gelpad, turning it while it is pressed in (--press)."""
        press, phase = divmod(self.step_count - PRESS_STEPS, PRESS_STEPS)
        if press < 0:  # the pads settle, their rest depth is captured
            return
        if phase == 0 and press > 0:  # park the previous shape again
            last = self.indenters[(press - 1) % len(SHAPES)]
            last.write_root_pose_to_sim_index(root_pose=last.data.default_root_pose.torch.clone())
        ids = [self.pad_body_ids[s] for s in ("left", "right")]
        side = int(self.robot.data.body_link_pos_w.torch[0, ids, 1].argmax())
        pose = self.robot.data.body_link_pose_w.torch[:, ids[side]]
        quat = pose[:, 3:]
        axis = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3)
        depth = PRESS_DEPTH * np.sin(np.pi * phase / PRESS_STEPS) ** 0.5
        pos = pose[:, :3] + math_utils.quat_apply(quat, axis) * float(RIGID_PAD_THICKNESS - depth)
        # +z of the shape points into the pad
        flip = math_utils.quat_mul(quat, torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.device).expand_as(quat))
        yaw = torch.full((self.num_envs,), 0.5 * np.pi * phase / PRESS_STEPS, device=self.device)
        rot = math_utils.quat_mul(flip, math_utils.quat_from_angle_axis(yaw, axis))
        if phase == 0:
            print(f"[INFO] pressing {SHAPES[press % len(SHAPES)].stem}")
        self.indenters[press % len(SHAPES)].write_root_pose_to_sim_index(root_pose=torch.cat([pos, rot], dim=1))

    def apply_grip_feedback(self):
        """Reaction of the cube on the gelpad links: the estimated normal force pushes each link away from the cube."""
        if not CUBE_IN_VBD or GRIP["force"] is None:
            return
        target = 1.0 if (self.fb_enabled and self.fb_gain > 0.0) else 0.0
        self.fb_ramp = min(1.0, max(0.0, self.fb_ramp + (1.0 if target else -1.0) * 2.0 * self.physics_dt))
        acc = GRIP["force"].numpy()
        if acc[3] > 0:  # average the soft contacts over the substeps of the last step
            self.grip = acc / acc[3]
            GRIP["force"].zero_()
        g = self.grip
        pad_contacts = g[2] > 0
        net = None  # net contact wrench on the object (world): force, torque about its COM, COM position
        if GRIP["wrench"] is not None:
            acc = GRIP["wrench"].numpy()
            n = max(acc[3], 1.0)
            net = (acc[0:3] / n, acc[4:7] / n, acc[7:10] / n)
            GRIP["wrench"].zero_()
            self.fb_tangent_force_raw = tuple(float(-x) if pad_contacts else 0.0 for x in net[0])
            self.fb_tangent_force = self.fb_tangent_force_raw
            self.fb_torque_vec = tuple(float(-x) if pad_contacts else 0.0 for x in net[1])
        if self.fb_ramp == 0.0 and self.fb_force == (0.0, 0.0):
            return  # feedback off: leave the wrench composer alone
        scale = self.fb_gain * self.fb_ramp
        ids = [self.pad_body_ids["left"], self.pad_body_ids["right"]]
        pose = self.robot.data.body_link_pos_w.torch[0, ids]
        plus_is_left = bool(pose[0, 1] > pose[1, 1])  # the link at larger y touches the +y side of the cube
        # pad "+y" / "-y" -> link index (0 = left, 1 = right)
        idx_plus, idx_minus = (0, 1) if plus_is_left else (1, 0)
        dev = self.device
        # reaction of the cube on each pad: the +y pad is pushed towards +y, the -y pad towards -y; applied at the contact centroid
        normal = torch.zeros(2, 3, device=dev)
        normal[idx_plus, 1], normal[idx_minus, 1] = float(g[0]), -float(g[1])
        point = pose.clone()  # default application point: the link
        for k, (w, o) in ((idx_plus, (g[0], 5)), (idx_minus, (g[1], 8))):
            if w > 1e-6:
                point[k] = torch.tensor(g[o : o + 3] / w, device=dev, dtype=torch.float32)
        com = self.robot.data.body_com_pos_w.torch[0, ids]  # link COM [2, 3]
        forces = normal.clone() * scale
        torques = torch.zeros(2, 3, device=dev)
        self._contact_drive(forces[:, 1].abs())
        normal_part = forces.clone()  # acts through the finger drives, see `_contact_drive`
        if self.fb_tangential and net is not None and pad_contacts:
            rest = torch.tensor([-net[0][0], 0.0, -net[0][2]], device=dev, dtype=torch.float32)
            forces += 0.5 * rest * scale
            if self.fb_torque:
                c = torch.tensor(net[2], device=dev, dtype=torch.float32)
                tau_net = torch.tensor(net[1], device=dev, dtype=torch.float32)
                # torque about the object COM that the pad forces already make, the rest is a pure torque split equally
                made = (torch.cross(point - c, normal, dim=-1)).sum(0)
                tau_res = -tau_net - made
                torques += (
                    torch.cross(point - com, normal, dim=-1)
                    + torch.cross((c - com), 0.5 * rest.expand(2, 3), dim=-1)
                    + 0.5 * tau_res
                ) * scale
        elif self.fb_torque:
            pass
        self.fb_force = (float(forces[idx_plus, 1]), float(forces[idx_minus, 1]))
        self.fb_torque_applied = tuple(float(x) for x in torques.sum(0))
        if net is not None:
            self.fb_lever = tuple(
                round(float(x) * 1000, 2) for x in (torch.tensor(net[2], device=dev) - com.mean(0))
            )  # cube COM - link COMs mid [mm]
        forces -= normal_part  # only friction, weight and torque are external
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces[None].contiguous(), torques=torques[None].contiguous(), body_ids=ids, is_global=True
        )

    def _contact_drive(self, contact_force: torch.Tensor):
        """Lets the gel push back on the fingers: ``contact_force`` per pad link (order of ``finger_ids``).

        Applying it as an external force is one step late, and the contact is much stiffer than the drive: the fingers
        bounce. Instead the contact is linearized around the current finger position, ``F(q') = F + kc (q - q')``, and
        that spring is made part of the drive, which the rigid solver handles within the step. Without motion this is
        exactly drive force = contact force. MuJoCo integrates stiffness explicitly: the extra damping ``kc dt`` makes
        the spring implicit.
        """
        kp, kd, kc = self.finger_kp, self.finger_kd, TUNE.contact_stiffness
        force = contact_force[None]
        on = force > 0.0
        q = self.robot.data.joint_pos.torch[:, self.finger_ids]
        cmd = self.finger_cmd
        stiffness = torch.where(on, kp + kc, kp)
        damping = torch.where(on, kd + TUNE.fb_damping + kc * self.physics_dt, kd)
        target = torch.where(on, (kp * cmd + force + kc * q) / (kp + kc), torch.full_like(q, cmd))
        self.robot.write_joint_stiffness_to_sim_index(stiffness=stiffness, joint_ids=self.finger_ids)
        self.robot.write_joint_damping_to_sim_index(damping=damping, joint_ids=self.finger_ids)
        self.robot.set_joint_position_target_index(target=target, joint_ids=self.finger_ids)
        self.robot.write_data_to_sim()

    def _get_dones(self):
        z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return z, z

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_observations(self):
        return {}

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if args_cli.press:
            for shape in self.indenters:
                shape.write_root_pose_to_sim_index(
                    root_pose=shape.data.default_root_pose.torch[env_ids].clone(), env_ids=env_ids
                )
        elif not args_cli.soft_cube:
            pose = self.cube.data.default_root_pose.torch[env_ids].clone()
            pose[:, :3] += self.scene.env_origins[env_ids]
            self.cube.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            self.cube.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids
            )
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        self.robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=env_ids)
        self.step_count = 0


T0 = time.time()


def setup_controls(env):
    """Finger slider and regrasp button for the Newton GL viewer (imgui) and, if available, a Kit window (omni.ui)."""
    state = {"mm": 40.0, "syncing": False}

    def set_finger(mm):
        state["mm"] = float(mm)
        env.manual_finger = float(mm) * 1e-3

    def release_manual():
        env.manual_finger = None

    def regrasp():
        env.regrasp_request = True

    def imgui_panel(imgui):
        imgui.separator()
        imgui.text("Gripper")
        # until touched, the slider shows the scripted command: dragging then starts at the current grasp
        shown = env.finger_cmd * 1e3 if env.manual_finger is None else state["mm"]
        changed, value = imgui.slider_float("Finger position [mm]", shown, 0.0, 40.0)
        if changed:
            set_finger(value)
        if CUBE_IN_VBD:
            _, env.fb_enabled = imgui.checkbox("Grip force feedback to fingers", env.fb_enabled)
            changed, value = imgui.slider_float("Feedback gain", env.fb_gain if env.fb_gain > 0 else 1.0, 0.0, 2.0)
            if changed:
                env.fb_gain = value
            if env.fb_enabled and env.fb_gain == 0.0:
                env.fb_gain = 1.0
            _, env.fb_tangential = imgui.checkbox("Include friction + weight", env.fb_tangential)
            _, env.fb_torque = imgui.checkbox("Include torque (contact points)", env.fb_torque)
            tq = env.fb_torque_vec
            imgui.text(f"object torque on pads: {tq[0]:+.3f} {tq[1]:+.3f} {tq[2]:+.3f} Nm")
            t = env.fb_tangent_force
            imgui.text(f"object reaction on pads: x={t[0]:+.2f} y={t[1]:+.2f} z={t[2]:+.2f} N")
            imgui.text(f"applied on pad links: {env.fb_force[0]:+.2f} / {env.fb_force[1]:+.2f} N")
        imgui.text(f"phase: {env.phase_name}  manual finger: {'off' if env.manual_finger is None else 'on'}")
        if imgui.button("Scripted finger"):
            release_manual()
        imgui.same_line()
        if imgui.button("Regrasp cube"):
            regrasp()

    n = 0
    for viz in env.sim._visualizers:
        viewer = getattr(viz, "_viewer", None)
        if viewer is not None and hasattr(viewer, "register_ui_callback"):
            viewer.register_ui_callback(imgui_panel, position="side")
            n += 1
    try:  # Kit viewport
        from omni import ui

        window = ui.Window("Gripper controls", width=320, height=140)
        with window.frame:
            with ui.VStack(spacing=6):
                ui.Label("Finger position per finger [mm]")
                model = ui.FloatSlider(min=0.0, max=40.0).model
                model.set_value(40.0)
                model.add_value_changed_fn(lambda m: None if state["syncing"] else set_finger(m.as_float))

                def sync_slider():
                    if env.manual_finger is None:
                        state["syncing"] = True
                        model.set_value(env.finger_cmd * 1e3)
                        state["syncing"] = False

                env.sync_controls = sync_slider
                with ui.HStack(spacing=6):
                    ui.Button("Scripted finger", clicked_fn=release_manual)
                    ui.Button("Regrasp cube", clicked_fn=regrasp)
        env._kit_controls = window  # keep a reference
    except Exception as e:  # noqa: BLE001 - no Kit UI with the plain Newton GL viewer
        print(f"[INFO] no Kit controls window: {e}")
    print(f"[INFO] gripper controls: {n} Newton viewer(s)")


def main():
    if args_cli.pinning == "admm":
        assert args_cli.coupler == "admm", "ADMM attachments need --coupler admm"
    if args_cli.soft_cube:
        print("[WARN] --soft_cube is experimental")
    install_attachment_hook()
    if CUBE_IN_VBD and not args_cli.press:
        install_grip_estimator()
        install_dst_body_force_hook()  # also switches the rigid gelpad colliders off
    cfg = SoftPickUpEnvCfg()
    global ROBOT_USD
    ROBOT_USD = cfg.robot.spawn.usd_path
    env = SoftPickUpEnv(cfg)
    register_gel_gravity_counter()
    if args_cli.soft_cube and TUNE.cube_gravity:
        register_cube_gravity()
    env.reset()
    env.setup_pads()
    print("[INFO]: Setup complete...")

    z0 = env.cube.data.root_link_pos_w.torch[0, 2].item()
    controls_ready = False
    for sensor in env.tactile.values():  # show the images in the "Tactile" section of the viewer
        sensor._prim_view.prims[0].GetAttribute("debug_tactile_rgb").Set(True)
    # --press: the arm has to be at rest first
    rest_step = PRESS_STEPS - 1 if args_cli.press else 30 * RENDER_EVERY
    while simulation_app.is_running():
        if env.sim.consume_reset_request():  # DirectRLEnv only handles this in `step`, which is not used here
            env.restart()
        env._pre_physics_step(None)
        env._apply_action()
        if not controls_ready:
            setup_controls(env)
            controls_ready = True
        env.sync_controls()
        if args_cli.log_grip and env.step_count % 15 == 0 and GRIP["force"] is not None:
            g = env.grip
            print(
                f"[GRIP] step {env.step_count} [{env.phase_name}] applied={env.fb_force[0]:+.2f}/{env.fb_force[1]:+.2f} N reaction xyz={env.fb_tangent_force[0]:+.2f},{env.fb_tangent_force[1]:+.2f},{env.fb_tangent_force[2]:+.3f} obj_torque={env.fb_torque_vec[0]:+.4f},{env.fb_torque_vec[1]:+.4f},{env.fb_torque_vec[2]:+.4f} lever_mm={env.fb_lever} link_torque_sum={env.fb_torque_applied[0]:+.4f},{env.fb_torque_applied[1]:+.4f},{env.fb_torque_applied[2]:+.4f} pad+y={g[0]:.2f} N pad-y={g[1]:.2f} N contacts={g[2]:.0f} edge/face={g[4]:.0f}"
            )
        env.scene.write_data_to_sim()
        env.sim.step(render=env.step_count % RENDER_EVERY == 0)
        env.scene.update(dt=env.physics_dt)

        log = env.step_count % (30 * RENDER_EVERY) == 0
        for side, sensor in env.tactile.items():
            if env.step_count == rest_step:  # the pads do not touch anything yet
                sensor.camera.capture_rest_depth()
            if env.step_count >= rest_step and env.step_count % RENDER_EVERY == 0:
                sensor.update(env.physics_dt, force_recompute=True)
            if log:
                depth = sensor.camera.data.output["depth"].torch[0, ..., 0] * 1000
                seen = depth[depth < depth.max() - 0.01]
                print(
                    f"[TACTILE] step {env.step_count:4d} [{env.phase_name}] {side}: depth of the pad surface [mm]"
                    f" min={depth.min():.3f} median={seen.median() if len(seen) else depth.max():.3f}"
                    f" center={depth[120, 160]:.3f} seen px={(depth < 33.9).float().mean():.3f}"
                )
        if log and not args_cli.press:
            cube_pos = env.cube.data.root_link_pos_w.torch[0]
            if CUBE_IN_VBD:  # the Isaac Lab cube view is stale when the VBD entry owns the cube: read the Newton state
                from isaaclab_newton.physics import NewtonManager as NM

                ci = [i for i, l in enumerate(NM.get_model().body_label) if "/cube" in l][0]
                cube_pos = torch.tensor(NM.get_state_0().body_q.numpy()[ci, :3], device=env.device)
            gap = {s: (p.data.nodal_pos_w.torch[0, :, :3].mean(0)[1] - cube_pos[1]).item() for s, p in env.pads.items()}
            print(
                f"step {env.step_count:4d} t={time.time() - T0:.0f}s [{env.phase_name:8s}] cube z={cube_pos[2].item():.4f} (lifted "
                f"{cube_pos[2].item() - z0:+.4f} m) pad-center y offset to cube: L={gap['left']:+.4f} R={gap['right']:+.4f}"
                f" | gelpad link z={env.robot.data.body_link_pos_w.torch[0, env.pad_body_ids['left'], 2].item():.3f}"
                f" fingers={env.robot.data.joint_pos.torch[0, env.finger_ids[0]].item():.4f}"
                f" pad min z={min(p.data.nodal_pos_w.torch[0, :, 2].min().item() for p in env.pads.values()) * 1000:.1f} mm"
                f" pad front-to-face L={(env.pads['left'].data.nodal_pos_w.torch[0, :, 1].max() - (cube_pos[1] - args_cli.cube_size / 2)).item() * 1000:+.2f} mm"
            )
        if args_cli.max_steps and env.step_count >= args_cli.max_steps:
            break
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        carb.log_error(err)
        carb.log_error(traceback.format_exc())
        raise
    finally:
        simulation.close()
