"""Franka with soft (Newton VBD) GelSight Mini gelpads screws a Factory M16 nut down a Factory M16 bolt.

Based on ``scripts/demos/pick_up/pick_up_soft_newton.py``: the robot is simulated by MJWarp; gelpads, nut and bolt are
simulated by one VBD solver (one-way coupling, the robot only drives the pads). The estimated pad->nut normal force acts
on the finger drives, so the gels stop the fingers. Nut and bolt collide through SDFs of their meshes.

Force feedback to the arm (GUI checkbox, experimental and off by default): the elastic forces of the gel at its pinned
back face are applied to the gelpad links, without the part along the finger axis which the finger drives handle. The
friction and torque part is not accurate: the VBD solver is not fully converged, and the reading changes by more than a
factor of two between 10 and 30 iterations.

The nut lies on the ground next to the bolt. The robot picks it up, sets it on the thread tip (in phase with the
thread, position and yaw corrected with the measured nut pose) and screws it on. "Twist" turns the wrist by 120 deg (the nut moves down by a third
of the 2 mm pitch), opens, turns back and grasps the nut again.

Usage:
    uv run --extra isaacsim python scripts/demos/newton/newton_nut_threading.py --viz newton_gl
    # headless
    ... newton_nut_threading.py --viz none --max_steps 1800
"""

from __future__ import annotations

import argparse
import contextlib
import math

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Screw a nut onto a bolt with a Franka that has soft gelpads.")
parser.add_argument("--friction", type=float, default=5.0, help="Friction coefficient gelpads <-> nut.")
parser.add_argument("--thread_friction", type=float, default=0.1, help="Friction coefficient nut <-> bolt.")
parser.add_argument("--pad_youngs_modulus", type=float, default=0.15e6, help="Young's modulus of the gel [Pa].")
parser.add_argument("--indentation", type=float, default=0.002, help="Gel compression per pad at the grasp [m].")
parser.add_argument("--twist_speed", type=float, default=40.0, help="Wrist speed while screwing [deg/s].")
parser.add_argument("--twists", type=int, default=3, help="Number of twists queued after placing the nut.")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after N steps (0 = run until closed).")
add_launcher_args(parser)
args_cli = parser.parse_args()

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

import traceback
from pathlib import Path

import carb
import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
import numpy as np
import torch
import warp as wp
from isaaclab.assets import AssetBaseCfg, DeformableObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonManager,
    NewtonSoftContactCfg,
    VBDSolverCfg,
)
from isaaclab_newton.sim.schemas import NewtonDeformableBodyPropertiesCfg
from isaaclab_newton.sim.spawners.materials import NewtonDeformableBodyMaterialCfg
from isaaclab_visualizers.kit import KitVisualizerCfg
from newton._src.solvers.vbd.particle_vbd_kernels import evaluate_volumetric_neo_hookean_force_and_hessian
from pxr import UsdPhysics
from tacex import TacExRobotCfg
from tacex_assets import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG

# time stepping and contact
PHYSICS_HZ, SUBSTEPS, VBD_ITERATIONS = 60, 4, 10
NUT_CONTACT_KE = 1.0e4  # nut <-> bolt penalty stiffness: stiffer contacts make the thread jam
GEL_CONTACT_STIFFNESS, FINGER_DAMPING = 8.0e4, 150.0  # gel spring inside the finger drive [N/m], [N s/m]
# low-pass of the force feedback to the arm: the gel is much stiffer than the arm and acts one step late
FEEDBACK_TIME_CONSTANT = 0.3  # [s]

# gelpad (frame of the gelpad link: back face at z=0, surface at z=thickness) [m]
GEL_SIZE, GEL_CELL = (25.25e-3, 20.75e-3, 4e-3), 1.0e-3
GEL_CENTER_OFFSET = (-0.25e-3, 0.5e-3)

# nut and bolt: the meshes of both Factory assets share the bolt frame, the nut at height h is on the thread when it
# is turned by h / pitch revolutions
THREAD_PITCH = 0.002
NUT_WIDTH = 0.024  # across flats
NUT_CENTER_Z = 0.0165  # middle of the nut mesh above its origin
BOLT_POS = (0.5, 0.0, 0.0)
NUT_YAW = math.pi / 6  # two flats face the fingers at the grasp
NUT_PICK_POS = (BOLT_POS[0], BOLT_POS[1] - 0.09)
NUT_REST_HEIGHT = -0.01  # lying on the ground (the mesh starts 10 mm above its origin)
# first contact with the bolt tip: 12 turns + 30 deg, in phase with the thread at NUT_YAW
NUT_PLACE_HEIGHT = THREAD_PITCH * (12 + 1 / 12)
SCREW_PRESS = 0.0003  # [m] the gripper leads the nut while screwing, so the gels push it into the thread

# motion
YAW_GRASP, YAW_TURNED = math.radians(60.0), math.radians(-60.0)  # negative yaw tightens a right-hand thread
FINGER_GRASP = NUT_WIDTH / 2 + 0.0003 - args_cli.indentation
FINGER_OPEN = 0.018  # clears the corners of the nut while turning back
FINGER_SPEED = 0.02  # [m/s], much faster tunnels the gels
TCP_ABOVE_NUT = 0.008  # TCP height above the middle of the nut at the grasp

# camera in front of the nut: it looks between the jaws of the gripper in its grasp orientation
CAMERA_LOOKAT = (BOLT_POS[0], BOLT_POS[1], BOLT_POS[2] + 0.035)
CAMERA_EYE = (
    CAMERA_LOOKAT[0] + 0.22 * math.cos(YAW_GRASP),
    CAMERA_LOOKAT[1] + 0.22 * math.sin(YAW_GRASP),
    CAMERA_LOOKAT[2] + 0.06,
)


def gel_tet_mesh_usd() -> Path:
    """Writes the gelpad (shallow dome on the front) as regular tet grid, 5 tets per cell, to ``~/.cache/tacex``."""
    from pxr import Gf, Usd, UsdGeom, Vt

    counts = [max(1, round(d / GEL_CELL)) for d in GEL_SIZE]
    axes = [np.linspace(-d / 2, d / 2, n + 1) for d, n in zip(GEL_SIZE, counts)]
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    points = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    u, v = points[:, 0] / (GEL_SIZE[0] / 2), points[:, 1] / (GEL_SIZE[1] / 2)
    top = GEL_SIZE[2] - 0.5e-3 * u**2 - 0.6e-3 * v**2
    edge = np.minimum(GEL_SIZE[0] / 2 - np.abs(points[:, 0]), GEL_SIZE[1] / 2 - np.abs(points[:, 1]))
    top -= 0.6e-3 * np.clip(1.0 - edge / 1.5e-3, 0.0, 1.0) ** 2  # rounded rim
    points[:, 2] = (points[:, 2] + GEL_SIZE[2] / 2) * top / GEL_SIZE[2] - GEL_SIZE[2] / 2

    def index(x, y, z):
        return (z * (counts[1] + 1) + y) * (counts[0] + 1) + x

    tets = []
    for z in range(counts[2]):
        for y in range(counts[1]):
            for x in range(counts[0]):
                v0, v1, v2, v3 = index(x, y, z), index(x + 1, y, z), index(x + 1, y, z + 1), index(x, y, z + 1)
                v4, v5 = index(x, y + 1, z), index(x + 1, y + 1, z)
                v6, v7 = index(x + 1, y + 1, z + 1), index(x, y + 1, z + 1)
                if (x & 1) ^ (y & 1) ^ (z & 1):
                    tets += [(v0, v1, v4, v3), (v2, v3, v6, v1), (v5, v4, v1, v6), (v7, v6, v3, v4), (v4, v1, v6, v3)]
                else:
                    tets += [(v1, v2, v5, v0), (v3, v0, v7, v2), (v4, v7, v0, v5), (v6, v5, v2, v7), (v5, v2, v7, v0)]
    tets = np.array(tets)
    a, b, c, d = (points[tets[:, i]] for i in range(4))
    negative = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    tets[negative] = tets[negative][:, [0, 2, 1, 3]]

    dst = Path.home() / ".cache/tacex/newton/gelpad_nut_threading.usda"
    dst.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/gelpad").GetPrim())
    tet_mesh = UsdGeom.TetMesh.Define(stage, "/gelpad/tet_mesh")
    tet_mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    tet_mesh.GetTetVertexIndicesAttr().Set(Vt.Vec4iArray([Gf.Vec4i(*map(int, t)) for t in tets]))
    stage.GetRootLayer().Export(str(dst))
    return dst


def soft_pad_cfg(name: str, usd_path: str) -> DeformableObjectCfg:
    e, nu = args_cli.pad_youngs_modulus, 0.45
    return DeformableObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.02, 0.02, 0.02), roughness=0.6),
            deformable_props=NewtonDeformableBodyPropertiesCfg(),
            physics_material=NewtonDeformableBodyMaterialCfg(
                density=1100.0,
                k_mu=e / (2.0 * (1.0 + nu)),
                k_lambda=e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
                particle_radius=5e-5,
            ),
        ),
        init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.0, 0.5, 0.1)),
    )


# MARK: Newton model and solver hooks

GRIP: dict = {"force": None, "right_start": 0}  # force: (left pad, right pad, substeps) accumulated pad->nut force


def prepare_builder(builder):
    """Edits of the Newton model before it is finalized."""
    import newton

    collide = int(newton.ShapeFlags.COLLIDE_SHAPES) | int(newton.ShapeFlags.COLLIDE_PARTICLES)
    # The friction of a contact is sqrt(mu_a * mu_b): the nut gets the gel friction, the bolt a tiny value such that
    # nut <-> bolt ends up at the thread friction
    nut_mu = args_cli.friction
    bolt_mu = args_cli.thread_friction**2 / nut_mu
    found = {"Nut": 0, "Bolt": 0}
    for i, label in enumerate(builder.shape_label):
        if "/gsmini_gelpad_" in label:
            builder.shape_flags[i] &= ~collide  # the soft pads replace this collider
            continue
        if "/gelsight_mini_case_" in label:
            # the case hull covers the gel. Its body must keep a collision shape (proxy of the coupler), so it is put
            # in the group that collides with nothing instead
            builder.shape_flags[i] &= ~int(newton.ShapeFlags.COLLIDE_PARTICLES)
            builder.shape_collision_group[i] = 0
            continue
        for name, mu in (("Nut", nut_mu), ("Bolt", bolt_mu)):
            if f"/{name}/" in label and builder.shape_flags[i] & collide:
                mesh = builder.shape_source[i]
                if mesh.sdf is None:
                    mesh.build_sdf(max_resolution=256, narrow_band_range=(-0.005, 0.005), margin=0.001)
                builder.shape_material_mu[i] = mu
                builder.shape_material_ke[i] = NUT_CONTACT_KE
                builder.shape_material_kd[i] = 0.0
                builder.shape_margin[i], builder.shape_gap[i] = 0.0, 0.001
                found[name] += 1
                print(f"[INFO] {label}: body {builder.shape_body[i]}, SDF mesh, mu={mu:g}")
    if not all(found.values()):
        raise RuntimeError(f"nut/bolt collision shapes not found: {found}, shapes: {builder.shape_label}")
    builder.tri_color = [(0.03, 0.03, 0.03)] * len(builder.tri_color)  # black gel
    for label, start in zip(builder._soft_label, builder._soft_particle_start):
        if label.endswith("/pad_right"):
            GRIP["right_start"] = start


@wp.kernel
def _grip_force_kernel(
    count: wp.array(dtype=int),
    indices: wp.array(dtype=wp.vec3i),
    shape: wp.array(dtype=int),
    body_pos: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3),
    ke: wp.array(dtype=float),
    pq: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    shape_body: wp.array(dtype=int),
    shape_margin: wp.array(dtype=float),
    body_q: wp.array(dtype=wp.transform),
    nut_body: int,
    right_start: int,
    out: wp.array(dtype=float),
):
    i = wp.tid()
    if i == 0:
        wp.atomic_add(out, 2, 1.0)  # substeps (Python counters do not run inside the captured graph)
    if i >= count[0]:
        return
    sh = shape[i]
    if sh < 0 or shape_body[sh] != nut_body or indices[i][1] >= 0:
        return
    p = indices[i][0]
    bx = wp.transform_point(body_q[nut_body], body_pos[i])
    pen = radius[p] + shape_margin[sh] - wp.dot(normal[i], pq[p] - bx)
    if pen > 0.0:
        wp.atomic_add(out, 1 if p >= right_start else 0, ke[i] * pen)


@wp.kernel
def _pad_wrench_kernel(
    tet_indices: wp.array2d(dtype=wp.int32),
    tet_poses: wp.array(dtype=wp.mat33),
    tet_materials: wp.array2d(dtype=float),
    q: wp.array(dtype=wp.vec3),
    side: wp.array(dtype=int),
    center: wp.array(dtype=wp.vec3),
    out: wp.array(dtype=wp.spatial_vector),
):
    """Wrench (about ``center``) of the elastic forces of the gel on its pinned nodes, per pad."""
    t = wp.tid()
    for v in range(4):
        i = tet_indices[t, v]
        pad = side[i]
        if pad < 0:
            continue
        f, _ = evaluate_volumetric_neo_hookean_force_and_hessian(
            t, v, q, q, tet_indices, tet_poses[t], tet_materials[t, 0], tet_materials[t, 1], 0.0, 1.0
        )
        wp.atomic_add(out, pad, wp.spatial_vector(f, wp.cross(q[i] - center[pad], f)))


def install_grip_estimator():
    """Wrap ``SolverVBD.step``: after each substep, sum the pad->nut penalty forces of the soft contacts."""
    from newton._src.solvers.vbd.solver_vbd import SolverVBD

    original = SolverVBD.step

    def patched(self, state_in, state_out, control, contacts, dt):
        original(self, state_in, state_out, control, contacts, dt)
        m = self.model
        if contacts is None or contacts.soft_contact_max == 0:
            return
        if GRIP["force"] is None:
            GRIP["nut"] = next(i for i, label in enumerate(m.body_label) if "/Nut" in label)
            GRIP["force"] = wp.zeros(3, dtype=float, device=m.device)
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
                state_out.particle_q,
                m.particle_radius,
                m.shape_body,
                m.shape_margin,
                state_out.body_q,
                GRIP["nut"],
                GRIP["right_start"],
                GRIP["force"],
            ],
            device=m.device,
        )

    SolverVBD.step = patched


@wp.kernel
def _add_weight_kernel(body_f: wp.array(dtype=wp.spatial_vector), body: int, weight: float):
    body_f[body] = body_f[body] + wp.spatial_vector(wp.vec3(0.0, 0.0, -weight), wp.vec3(0.0, 0.0, 0.0))


def install_nut_weight():
    """Weight of the nut as external force: model gravity is off (Newton ignores ``disable_gravity`` of the arm), and
    gravity on the gels in the VBD solver reads as about 10 N of sag per pad, as it is not fully converged."""
    from newton._src.solvers.coupled.solver_coupled_proxy import SolverCoupledProxy

    model = NewtonManager.get_model()
    nut = next(i for i, label in enumerate(model.body_label) if "/Nut" in label)
    mass = float(model.body_mass.numpy()[nut])

    def add_weight(state):  # a Warp kernel: this runs inside the captured physics graph
        wp.launch(_add_weight_kernel, dim=1, inputs=[state.body_f, nut, 9.81 * mass], device=model.device)

    NewtonManager.register_state_force_callback(add_weight)

    # the coupler forwards the global body forces only to the source entry of the proxy (the robot): also to the nut's
    original = SolverCoupledProxy._step_proxy

    def patched(self, state_in, control, contacts, dt, iteration_restart=False):
        self._set_body_force_input(self._entries["soft"], state_in.body_f, dt=dt)
        return original(self, state_in, control, contacts, dt, iteration_restart)

    SolverCoupledProxy._step_proxy = patched


def install_builder_hook():
    from isaaclab_contrib.coupling.coupler import NewtonCouplerManager

    original = NewtonCouplerManager._prepare_builder_for_finalize.__func__

    def prepare(cls, builder):
        original(cls, builder)
        prepare_builder(builder)

    NewtonCouplerManager._prepare_builder_for_finalize = classmethod(prepare)


def make_coupler_cfg():
    return CouplerProxyCfg(
        entries=[
            CouplerEntryCfg(
                name="rigid",
                solver_cfg=MJWarpSolverCfg(cone="elliptic", impratio=10.0, ls_iterations=50, integrator="implicitfast"),
                bodies=[r"/World/envs/env_[^/]+/Robot"],
                include_static_shapes=False,
            ),
            CouplerEntryCfg(
                name="soft",
                solver_cfg=VBDSolverCfg(
                    iterations=VBD_ITERATIONS,
                    rigid_body_contact_buffer_size=512,
                    rigid_body_particle_contact_buffer_size=8192,
                    rigid_compliant_alm=True,
                ),
                all_particles=True,
                bodies=[r"/World/envs/env_[^/]+/(Nut|Bolt)(/.*)?"],
                include_static_shapes=True,
            ),
        ],
        # the coupler needs a proxy mapping to step; with relaxation 0 nothing flows back to the robot
        proxies=[
            CouplerProxyMappingCfg(
                source="rigid",
                destination="soft",
                bodies=[r"/World/envs/env_[^/]+/Robot/gelsight_mini_case_(left|right)"],
                mode="lagged",
                proxy_relaxation=0.0,
                collide_interval=1,
                collision_pipeline=NewtonCollisionPipelineCfg(),
            )
        ],
        iterations=1,
    )


# MARK: environment


@configclass
class NutThreadingSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2000)
    )
    bolt = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Bolt",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_bolt_m16.usd",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=BOLT_POS),
    )
    nut = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Nut",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_nut_m16.usd",
            mass_props=sim_utils.MassPropertiesCfg(mass=0.03),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(*NUT_PICK_POS, BOLT_POS[2] + NUT_REST_HEIGHT),
            rot=(0.0, 0.0, math.sin(NUT_YAW / 2), math.cos(NUT_YAW / 2)),
        ),
    )


@configclass
class NutThreadingEnvCfg(DirectRLEnvCfg):
    viewer: ViewerCfg = ViewerCfg(eye=CAMERA_EYE, lookat=CAMERA_LOOKAT)
    decimation = 1
    sim: SimulationCfg = SimulationCfg(
        dt=1 / PHYSICS_HZ,
        default_visualizer_cfg=KitVisualizerCfg(eye=CAMERA_EYE, lookat=CAMERA_LOOKAT),
        gravity=(0.0, 0.0, 0.0),  # Newton ignores disable_gravity of the arm, see `setup_pads`
        physics=NewtonCfg(
            solver_cfg=make_coupler_cfg(),
            soft_contact_cfg=NewtonSoftContactCfg(
                soft_contact_ke=1.0e4, soft_contact_kd=1.0e-3, soft_contact_mu=args_cli.friction
            ),
            num_substeps=SUBSTEPS,
        ),
    )
    scene: NutThreadingSceneCfg = NutThreadingSceneCfg(num_envs=1, env_spacing=1.5, replicate_physics=True)
    robot: TacExRobotCfg = TacExRobotCfg.from_articulation_cfg(
        FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG, ik_body_name="TCP", prim_path="{ENV_REGEX_NS}/Robot"
    )
    episode_length_s = 0
    action_space = 0
    observation_space = 0
    state_space = 0


class NutThreadingEnv(DirectRLEnv):
    cfg: NutThreadingEnvCfg

    # (name, duration [s], gripper yaw, gripper xy, nut height, finger position): each phase ramps to these values.
    # The nut height is relative to the bolt origin, None: follow the measured nut.
    START = (
        ("approach", 1.5, YAW_GRASP, NUT_PICK_POS, NUT_REST_HEIGHT + 0.07, FINGER_OPEN),
        ("descend", 1.0, YAW_GRASP, NUT_PICK_POS, NUT_REST_HEIGHT, FINGER_OPEN),
        ("grasp", 1.0, YAW_GRASP, NUT_PICK_POS, NUT_REST_HEIGHT, FINGER_GRASP),
        ("lift", 2.0, YAW_GRASP, NUT_PICK_POS, 0.045, FINGER_GRASP),
        ("carry", 3.0, YAW_GRASP, BOLT_POS[:2], 0.045, FINGER_GRASP),
        ("align", 1.5, YAW_GRASP, BOLT_POS[:2], 0.029, FINGER_GRASP),
        ("place", 2.0, YAW_GRASP, BOLT_POS[:2], NUT_PLACE_HEIGHT, FINGER_GRASP),
    )
    TWIST = (
        ("screw", 120.0 / args_cli.twist_speed, YAW_TURNED, BOLT_POS[:2], None, FINGER_GRASP),
        ("open", 0.5, YAW_TURNED, BOLT_POS[:2], None, FINGER_OPEN),
        ("turn back", 2.0, YAW_GRASP, BOLT_POS[:2], None, FINGER_OPEN),
        ("close", 0.8, YAW_GRASP, BOLT_POS[:2], None, FINGER_GRASP),
    )

    def __init__(self, cfg: NutThreadingEnvCfg, **kwargs):
        gel_usd = str(gel_tet_mesh_usd())
        cfg.robot.newton_gelpad_checkbox = False  # rigid gelpad meshes hidden with --viz newton_gl
        cfg.scene.robot = cfg.robot
        cfg.scene.pad_left = soft_pad_cfg("pad_left", gel_usd)
        cfg.scene.pad_right = soft_pad_cfg("pad_right", gel_usd)
        super().__init__(cfg, **kwargs)
        self.robot = self.scene["robot"]
        self.pads = {"left": self.scene["pad_left"], "right": self.scene["pad_right"]}
        self.pad_body_ids = {s: self.robot.find_bodies(f"gsmini_gelpad_{s}")[0][0] for s in self.pads}
        self.finger_ids = self.robot.find_joints("panda_finger.*")[0]
        hand = cfg.robot.actuators["panda_hand"]
        self.finger_kp, self.finger_kd = hand.stiffness, hand.damping
        self.pad_local: dict[str, torch.Tensor] = {}
        self.pad_back: dict[str, torch.Tensor] = {}
        self.twist_requests = args_cli.twists
        self.fb_enabled = False  # GUI checkbox: force feedback to the arm (experimental)
        self.restart_motion()

    def _setup_scene(self):
        """The soft pads replace the rigid gelpad colliders (USD edit, before the Newton model is built)."""
        stage = self.sim.stage
        for env_prim in stage.GetPrimAtPath("/World/envs").GetChildren():
            for side in ("left", "right"):
                mesh = stage.GetPrimAtPath(f"{env_prim.GetPath()}/Robot/gsmini_gelpad_{side}/mesh")
                UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Set(False)

    # MARK: gelpad pinning

    def setup_pads(self):
        """Rest nodes in the gelpad link frame and the pinned back face, also made kinematic in the VBD entry."""
        offset = torch.tensor([*GEL_CENTER_OFFSET, 0.0], device=self.device)
        self.targets = {}
        soft = NewtonManager._solver._entries["soft"]
        for s, pad in self.pads.items():
            rest = pad.data.default_nodal_state_w.torch[..., :3].clone()
            origin = torch.cat([rest[..., :2].mean(dim=1), rest[..., 2].min(dim=1).values[:, None]], dim=1)[:, None]
            self.pad_local[s] = rest - origin + offset
            self.pad_back[s] = self.pad_local[s][..., 2] < 1e-4
            self.targets[s] = pad.data.nodal_kinematic_target.torch.clone()
            self.targets[s][..., 3] = torch.where(self.pad_back[s], 0.0, 1.0)  # 0: kinematic, 1: free
            # the coupled solver steps VBD on its own model view with copies of the masses and flags
            offsets = wp.to_torch(pad._particle_offsets).long()
            pinned = (offsets[:, None] + self.pad_back[s].nonzero()[:, 1].view(offsets.shape[0], -1)).flatten()
            local = wp.to_torch(soft.particle_global_to_local).long()[pinned]
            wp.to_torch(soft.view.particle_inv_mass)[local] = 0.0
            wp.to_torch(soft.view.particle_flags)[local] = 0

        # pinned particles of the Newton model, labelled by pad (0: left, 1: right), for the force feedback
        model = NewtonManager.get_model()
        side = torch.full((model.particle_count,), -1, dtype=torch.int32, device=self.device)
        for i, (s, pad) in enumerate(self.pads.items()):
            offsets = wp.to_torch(pad._particle_offsets).long()
            side[(offsets[:, None] + self.pad_back[s].nonzero()[:, 1].view(offsets.shape[0], -1)).flatten()] = i
        self.pin_side = wp.from_torch(side, dtype=wp.int32)
        self.pad_wrench = wp.zeros(2, dtype=wp.spatial_vector, device=model.device)

    def pad_targets(self, s: str, dt: float = 0.0) -> torch.Tensor:
        """Nodes in world frame, predicted ``dt`` ahead: targets stay fixed during a step."""
        link_id = self.pad_body_ids[s]
        pose = self.robot.data.body_link_pose_w.torch[:, link_id]
        pos = pose[:, None, :3]
        points = math_utils.quat_apply(pose[:, None, 3:].expand(-1, self.pad_local[s].shape[1], -1), self.pad_local[s])
        points += pos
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

    # MARK: scripted motion

    def restart_motion(self):
        self.step_count = 0
        self.queue = list(self.START)
        self.phase, self.phase_t = None, 0.0
        self.yaw, self.finger = YAW_GRASP, FINGER_OPEN
        self.xy, self.height = NUT_PICK_POS, NUT_REST_HEIGHT + 0.07
        self.xy_correction, self.yaw_correction, self.height_correction = np.zeros(2), 0.0, 0.0
        self.twists_done = 0
        self.arm_force = np.zeros(3)  # [N] gel reaction fed back to the arm, sum of both pads
        self.arm_torque = 0.0  # [Nm] its moment about the bolt axis
        self.wrench = 0.0  # filtered wrench of the two pads, see `_force_feedback`

    def nut_pose(self) -> tuple[np.ndarray, float, float]:
        """xy [m], height above the bolt origin [m] and yaw [rad] of the nut, read from the Newton state."""
        if "nut" not in GRIP:
            return np.array(NUT_PICK_POS), NUT_REST_HEIGHT, NUT_YAW
        q = NewtonManager.get_state_0().body_q.numpy()[GRIP["nut"]]
        x, y, z, w = q[3:]
        return q[:2].copy(), float(q[2]) - BOLT_POS[2], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def restart(self):
        """Puts the scene back to its initial state ("Reset Episode" button of the viewer)."""
        self.reset()
        if GRIP["force"] is not None:
            nut = GRIP["nut"]  # only the nut: the default body poses of the model are not those of the robot's reset
            default = wp.to_torch(NewtonManager.get_model().body_q)[nut]
            for state in (NewtonManager.get_state_0(), NewtonManager.get_state_1()):
                wp.to_torch(state.body_q)[nut] = default
                wp.to_torch(state.body_qd)[nut] = 0.0
            GRIP["force"].zero_()
        self.robot.write_joint_stiffness_to_sim_index(stiffness=self.finger_kp, joint_ids=self.finger_ids)
        self.robot.write_joint_damping_to_sim_index(damping=self.finger_kd, joint_ids=self.finger_ids)
        self.twist_requests = args_cli.twists
        self.restart_motion()

    def _advance(self) -> None:
        """Moves yaw, position and finger command along the current phase."""
        if self.phase is None:
            if not self.queue and self.twist_requests > 0:
                self.twist_requests -= 1
                self.queue = list(self.TWIST)
            if not self.queue:
                return
            self.phase = self.queue.pop(0)
            self.phase_t = 0.0
            self.phase_from = (self.yaw, self.xy, self.height, self.finger)
            if self.phase[4] is None:  # start at the measured nut: no jump
                self.phase_from = (self.yaw, self.xy, self.nut_pose()[1], self.finger)
        name, duration, yaw, xy, height, finger = self.phase
        self.phase_t += self.physics_dt
        a = min(1.0, self.phase_t / duration)
        a = a * a * (3.0 - 2.0 * a)  # smooth start and stop
        yaw0, xy0, height0, finger0 = self.phase_from
        self.yaw = yaw0 + a * (yaw - yaw0)
        self.xy = tuple(x0 + a * (x1 - x0) for x0, x1 in zip(xy0, xy))
        if height is not None:
            self.height = height0 + a * (height - height0)
        max_step = FINGER_SPEED * self.physics_dt
        self.finger = min(self.finger + max_step, max(self.finger - max_step, finger0 + a * (finger - finger0)))
        if self.phase_t >= duration:
            if name == "screw":
                self.twists_done += 1
            self.phase = None

    @property
    def phase_name(self) -> str:
        return "hold" if self.phase is None else self.phase[0]

    def _pre_physics_step(self, actions):
        self._advance()
        base = self.robot.data.root_link_pos_w.torch
        nut_xy, nut_height, nut_yaw = self.nut_pose()
        # while the nut is carried onto the bolt, integrate its pose error into the gripper command
        if self.phase_name in ("align", "place"):
            error = np.array(BOLT_POS[:2]) - nut_xy
            self.xy_correction = np.clip(self.xy_correction + 0.05 * error, -0.006, 0.006)
            yaw_error = (NUT_YAW - nut_yaw + math.pi) % (2 * math.pi) - math.pi
            self.yaw_correction = float(np.clip(self.yaw_correction + 0.05 * yaw_error, -0.4, 0.4))
            # the nut slid down in the grip while carried
            height_error = self.height - nut_height
            self.height_correction = float(np.clip(self.height_correction + 0.05 * height_error, -0.012, 0.012))
        height = self.height
        if self.phase_name in ("hold", "screw", "open", "turn back", "close"):  # follow the nut down the thread
            height = nut_height - (SCREW_PRESS if self.phase_name == "screw" else 0.0)
            self.height = height
        if self.phase_name == "turn back":  # the open gripper moves back to the nominal grasp height
            self.height_correction *= 0.95
        goal = torch.tensor([BOLT_POS], device=self.device)
        goal[0, :2] = torch.tensor(np.array(self.xy) + self.xy_correction, device=self.device, dtype=torch.float32)
        goal[0, 2] += height + NUT_CENTER_Z + TCP_ABOVE_NUT + self.height_correction
        goal = goal + self.scene.env_origins
        angles = torch.tensor([[math.pi, 0.0, self.yaw + self.yaw_correction]], device=self.device)
        quat = math_utils.quat_from_euler_xyz(angles[:, 0], angles[:, 1], angles[:, 2])  # gripper points down
        self.robot.set_ee_pose_target(goal - base, quat)
        self.robot.set_joint_position_target_index(
            target=torch.full((self.num_envs, 2), self.finger, device=self.device), joint_ids=self.finger_ids
        )

    def _apply_action(self):
        if self.step_count == 0:
            self.place_pads()
        for s, pad in self.pads.items():
            self.targets[s][..., :3] = self.pad_targets(s, dt=self.physics_dt)
            pad.write_nodal_kinematic_target_to_sim_index(self.targets[s])
        if self.step_count > 0:  # the pads are placed at step 0
            self._force_feedback()
        self._contact_drive()
        self.step_count += 1

    # NOTE on force feedback: what reaches the robot and what does not
    #
    # 1. Grip (normal) force -> finger drives, see `_contact_drive`. Always on. Estimated from the penalty contacts
    #    pad <-> nut. This is what stops the fingers at the nut.
    # 2. Reaction of the gels (friction, twist torque, weight) -> gelpad links of the arm, `_force_feedback` below.
    #    Experimental and OFF by default: the numbers cannot be trusted yet.
    #
    # How 2. works: the pads are only coupled one-way (the robot moves their pinned back nodes), so the force on the
    # sensor is read from the elastic forces of the gel on those pinned nodes.
    # What goes wrong: VBD does not converge within the iterations we can afford. The free gel nodes then trail the
    # pinned ones whenever the gripper moves, and this error reads like a contact force:
    #   - up to ~8 N per pad while the arm travels with nothing touching the pads,
    #   - twist torque about the bolt of -38 mNm with 10 iterations but -15 mNm with 30, and with the sign of the nut
    #     helping the twist instead of resisting it,
    #   - fed back unfiltered, it made the arm controller diverge or push the nut far down the bolt.
    # The contact gating, the phase selection and the low-pass filter below keep it stable, they do not make it
    # accurate. Gravity on the gels has the same problem (~13 N of false sag), so only the nut gets a weight.
    # Ideas for a usable version: read the wrench from the contacts on the nut, or converge the gels much better.

    def _force_feedback(self):
        """Applies the reaction of the gels (friction, torque, weight) to the gelpad links. Experimental, see above."""
        model = NewtonManager.get_model()
        ids = [self.pad_body_ids["left"], self.pad_body_ids["right"]]
        com = self.robot.data.body_com_pos_w.torch[0, ids]
        self.pad_wrench.zero_()
        wp.launch(
            _pad_wrench_kernel,
            dim=model.tet_count,
            inputs=[
                model.tet_indices,
                model.tet_poses,
                model.tet_materials,
                NewtonManager.get_state_0().particle_q,
                self.pin_side,
                wp.from_torch(com.contiguous(), dtype=wp.vec3),
                self.pad_wrench,
            ],
            device=model.device,
        )
        # only for pads in contact while the arm does not travel: the gels lag behind a moving sensor (the VBD
        # solver is not fully converged), which reads as several Newton
        active = self.fb_enabled and self.phase_name in ("grasp", "hold", "screw", "close")
        contact = torch.tensor(self.grip > 0.0, device=self.device, dtype=torch.float32)
        wrench = wp.to_torch(self.pad_wrench) * contact[:, None] * float(active)
        self.wrench = self.wrench + (wrench - self.wrench) * self.physics_dt / FEEDBACK_TIME_CONSTANT
        wrench = self.wrench
        # the force along the finger axis already acts through the finger drives, see `_contact_drive`
        pos = self.robot.data.body_link_pos_w.torch[0, ids]
        axis = torch.nn.functional.normalize(pos[0] - pos[1], dim=0)
        axial = (wrench[:, :3] @ axis)[:, None] * axis
        forces = wrench[:, :3] - axial
        torques = wrench[:, 3:] - torch.cross(pos - com, axial, dim=-1)  # and its moment (it acts at the pad)
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces[None].contiguous(), torques=torques[None].contiguous(), body_ids=ids, is_global=True
        )
        lever = com - (torch.tensor(BOLT_POS, device=self.device) + self.scene.env_origins[0])
        self.arm_force = forces.sum(0).cpu().numpy()
        self.arm_torque = float((torques + torch.cross(lever, forces, dim=-1))[:, 2].sum())

    def _contact_drive(self):
        """Lets the gel push back on the fingers.

        The contact is linearized around the current finger position, ``F(q') = F + kc (q - q')``, and that spring is
        made part of the finger drive, which the rigid solver handles within the step (applied as external force it is
        one step late and the fingers bounce). The extra damping ``kc dt`` makes the explicit MuJoCo spring implicit.
        """
        if GRIP["force"] is None:
            return
        acc = GRIP["force"].numpy()
        GRIP["force"].zero_()
        self.grip = acc[:2] / max(acc[2], 1.0)  # average over the substeps: (left, right) [N]
        kp, kd, kc = self.finger_kp, self.finger_kd, GEL_CONTACT_STIFFNESS
        force = torch.tensor(self.grip[None], device=self.device, dtype=torch.float32)
        on = force > 0.0
        q = self.robot.data.joint_pos.torch[:, self.finger_ids]
        stiffness = torch.where(on, kp + kc, kp)
        damping = torch.where(on, kd + FINGER_DAMPING + kc * self.physics_dt, kd)
        target = torch.where(on, (kp * self.finger + force + kc * q) / (kp + kc), torch.full_like(q, self.finger))
        self.robot.write_joint_stiffness_to_sim_index(stiffness=stiffness, joint_ids=self.finger_ids)
        self.robot.write_joint_damping_to_sim_index(damping=damping, joint_ids=self.finger_ids)
        self.robot.set_joint_position_target_index(target=target, joint_ids=self.finger_ids)
        self.robot.write_data_to_sim()

    grip = np.zeros(2)

    def _get_dones(self):
        z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return z, z

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_observations(self):
        return {}

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        self.robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=env_ids)


def setup_controls(env):
    """ "Twist" button for the Newton GL viewer (imgui) and, if available, a Kit window (omni.ui)."""

    def twist():
        env.twist_requests += 1

    def status():
        height = env.nut_pose()[1]
        placed = env.phase_name in ("hold", "screw", "open", "turn back", "close")
        return (
            f"phase: {env.phase_name}  twists: {env.twists_done} (+{env.twist_requests} queued)\n"
            f"nut screwed down: {max(0.0, NUT_PLACE_HEIGHT - height) * 1000 if placed else 0.0:.2f} mm\n"
            f"grip force: {env.grip[0]:.1f} / {env.grip[1]:.1f} N\n"
            f"on arm: force {env.arm_force[0]:+.2f} {env.arm_force[1]:+.2f} {env.arm_force[2]:+.2f} N\n"
            f"on arm: torque about bolt {env.arm_torque * 1000:+.1f} mNm"
        )

    def imgui_panel(imgui):
        imgui.separator()
        if imgui.button("Twist"):
            twist()
        _, env.fb_enabled = imgui.checkbox("Force feedback to arm (experimental)", env.fb_enabled)
        imgui.text(status())

    for viz in env.sim._visualizers:
        viewer = getattr(viz, "_viewer", None)
        if viewer is not None and hasattr(viewer, "register_ui_callback"):
            viewer.register_ui_callback(imgui_panel, position="side")
    env.sync_controls = lambda: None
    try:  # Kit viewport
        from omni import ui

        window = ui.Window("Nut threading", width=320, height=200)
        with window.frame:
            with ui.VStack(spacing=6):
                ui.Button("Twist", clicked_fn=twist, height=32)
                with ui.HStack(height=20, spacing=6):
                    box = ui.CheckBox(width=20).model
                    box.set_value(env.fb_enabled)
                    box.add_value_changed_fn(lambda m: setattr(env, "fb_enabled", m.as_bool))
                    ui.Label("Force feedback to arm (experimental)")
                label = ui.Label(status())

        def sync():
            label.text = status()

        env.sync_controls = sync
        env._kit_controls = window  # keep a reference
    except Exception as e:  # noqa: BLE001 - no Kit UI with the plain Newton GL viewer
        print(f"[INFO] no Kit controls window: {e}")


def main():
    install_builder_hook()
    install_grip_estimator()
    env = NutThreadingEnv(NutThreadingEnvCfg())
    install_nut_weight()
    env.reset()
    env.setup_pads()
    setup_controls(env)
    print("[INFO]: Setup complete...")

    yaw_prev, turned = NUT_YAW, 0.0
    while simulation_app.is_running():
        if env.sim.consume_reset_request():  # DirectRLEnv only handles this in `step`, which is not used here
            env.restart()
            yaw_prev, turned = NUT_YAW, 0.0
        env._pre_physics_step(None)
        env._apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=True)
        env.scene.update(dt=env.physics_dt)

        nut_xy, height, yaw = env.nut_pose()
        turned += (yaw - yaw_prev + math.pi) % (2 * math.pi) - math.pi
        yaw_prev = yaw
        if env.step_count % 30 == 0:
            env.sync_controls()
            q = env.robot.data.joint_pos.torch[0]
            print(
                f"step {env.step_count:4d} [{env.phase_name:9s}] twists={env.twists_done}"
                f" nut turned={math.degrees(turned):+7.1f} deg down={(NUT_PLACE_HEIGHT - height) * 1000:+.3f} mm"
                f" xy_err={(nut_xy[0] - BOLT_POS[0]) * 1000:+.2f},{(nut_xy[1] - BOLT_POS[1]) * 1000:+.2f} mm"
                f" grip={env.grip[0]:.1f}/{env.grip[1]:.1f} N finger={q[env.finger_ids[0]].item() * 1000:.2f} mm"
                f" wrist joint={math.degrees(q[6].item()):+.0f} deg"
                f" arm F={env.arm_force[0]:+.2f},{env.arm_force[1]:+.2f},{env.arm_force[2]:+.2f} N"
                f" Tz={env.arm_torque * 1000:+.1f} mNm"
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
