# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Franka with rigid hydroelastic GelSight Mini gelpads screws a Factory M16 nut down a Factory M16 bolt.

Variant of ``newton_nut_threading.py`` with the same pick, place and twist motion. Instead of soft gels in the VBD
solver, the rigid gelpads of the robot collide with the nut through Newton's SDF-based hydroelastic contacts
(https://newton-physics.github.io/newton/stable/concepts/hydroelastic.html), which VBD does not support. Robot, nut and
bolt are simulated by one MJWarp solver; nut and bolt collide through SDFs of their meshes with point contacts.

The pads do not deform: they are compliant only in the contact model, so ``--kh`` replaces the Young's modulus. The
force feedback to the arm of the original is not needed, the contacts act on the robot directly.

Usage:
    uv run --extra isaacsim python scripts/demos/newton/newton_nut_threading_hydroelastic.py --viz newton_gl
    # headless
    ... newton_nut_threading_hydroelastic.py --viz none --max_steps 1900
"""

from __future__ import annotations

import argparse
import contextlib
import math

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Screw a nut onto a bolt with a Franka with hydroelastic gelpads.")
parser.add_argument("--kh", type=float, default=3.0e11, help="Hydroelastic stiffness of the gelpads [N/m^3].")
parser.add_argument("--nut_kh", type=float, default=1.0e13, help="Hydroelastic stiffness of the nut [N/m^3].")
parser.add_argument("--friction", type=float, default=1.5, help="Friction coefficient gelpads <-> nut.")
parser.add_argument("--thread_friction", type=float, default=0.1, help="Friction coefficient nut <-> bolt.")
parser.add_argument("--indentation", type=float, default=0.002, help="Commanded overlap per pad at the grasp [m].")
parser.add_argument("--twist_speed", type=float, default=40.0, help="Wrist speed while screwing [deg/s].")
parser.add_argument("--twists", type=int, default=3, help="Number of twists queued after placing the nut.")
parser.add_argument("--substeps", type=int, default=16, help="Physics substeps per 1/60 s.")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after N steps (0 = run until closed).")
add_launcher_args(parser)
args_cli = parser.parse_args()

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

import traceback

import numpy as np
import torch
import warp as wp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonManager
from isaaclab_newton.physics.newton_collision_cfg import HydroelasticSDFCfg
from isaaclab_visualizers.kit import KitVisualizerCfg

import carb

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from tacex import TacExRobotCfg
from tacex_assets import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG

PHYSICS_HZ = 60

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
SCREW_PRESS = 0.0003  # [m] the gripper leads the nut while screwing, so the pads push it into the thread

# motion
YAW_GRASP, YAW_TURNED = math.radians(60.0), math.radians(-60.0)  # negative yaw tightens a right-hand thread
FINGER_GRASP = NUT_WIDTH / 2 + 0.0003 - args_cli.indentation
FINGER_OPEN = 0.018  # clears the corners of the nut while turning back
FINGER_SPEED = 0.02  # [m/s]
TCP_ABOVE_NUT = 0.008  # TCP height above the middle of the nut at the grasp

# camera in front of the nut: it looks between the jaws of the gripper in its grasp orientation
CAMERA_LOOKAT = (BOLT_POS[0], BOLT_POS[1], BOLT_POS[2] + 0.035)
CAMERA_EYE = (
    CAMERA_LOOKAT[0] + 0.22 * math.cos(YAW_GRASP),
    CAMERA_LOOKAT[1] + 0.22 * math.sin(YAW_GRASP),
    CAMERA_LOOKAT[2] + 0.06,
)


# MARK: Newton model


def prepare_builder(builder):
    """Edits of the Newton model before it is finalized: hydroelastic pads and nut, friction, SDFs."""
    from newton import ShapeFlags

    collide = int(ShapeFlags.COLLIDE_SHAPES)
    priority = builder.custom_attributes["mujoco:geom_priority"]
    if priority.values is None:
        priority.values = {}
    found = {"gelpad": 0, "Nut": 0, "Bolt": 0}
    for i, label in enumerate(builder.shape_label):
        if "/gelsight_mini_case_" in label:
            builder.shape_flags[i] &= ~collide  # the case hull covers the gel
            continue
        name = next(
            (n for n, key in (("gelpad", "/gsmini_gelpad_"), ("Nut", "/Nut/"), ("Bolt", "/Bolt/")) if key in label),
            None,
        )
        if name is None or not builder.shape_flags[i] & collide:
            continue
        mesh = builder.shape_source[i]
        builder.shape_margin[i], builder.shape_gap[i] = 0.0, 0.001
        if mesh.sdf is None:
            mesh.build_sdf(
                max_resolution=256, narrow_band_range=(-0.005, 0.005), margin=0.001, scale=tuple(builder.shape_scale[i])
            )
        if name == "gelpad":
            # MuJoCo takes the larger friction of two geoms, unless one has the higher priority: the pads do
            builder.shape_material_mu[i] = args_cli.friction
            priority.values[i] = 1
        else:
            builder.shape_material_mu[i] = args_cli.thread_friction
        if name != "Bolt":  # nut <-> bolt stays a point contact, hydroelastic needs the flag on both shapes
            builder.shape_flags[i] |= int(ShapeFlags.HYDROELASTIC)
            builder.shape_material_kh[i] = args_cli.kh if name == "gelpad" else args_cli.nut_kh
        found[name] += 1
        print(f"[INFO] {label}: {name}, watertight={mesh.is_watertight}", flush=True)
    if not all(found.values()):
        raise RuntimeError(f"collision shapes not found: {found}, shapes: {builder.shape_label}")


def install_builder_hook():
    original = NewtonManager._prepare_builder_for_finalize.__func__

    def prepare(cls, builder):
        original(cls, builder)
        prepare_builder(builder)

    NewtonManager._prepare_builder_for_finalize = classmethod(prepare)


@wp.kernel
def _add_weight_kernel(body_f: wp.array(dtype=wp.spatial_vector), body: int, weight: float):
    body_f[body] = body_f[body] + wp.spatial_vector(wp.vec3(0.0, 0.0, -weight), wp.vec3(0.0, 0.0, 0.0))


def nut_body() -> int:
    return next(i for i, label in enumerate(NewtonManager.get_model().body_label) if "/Nut" in label)


def install_nut_weight():
    """Weight of the nut as external force: model gravity is off (Newton ignores ``disable_gravity`` of the arm)."""
    model = NewtonManager.get_model()
    nut = nut_body()
    mass = float(model.body_mass.numpy()[nut])

    def add_weight(state):  # a Warp kernel: this runs inside the captured physics graph
        wp.launch(_add_weight_kernel, dim=1, inputs=[state.body_f, nut, 9.81 * mass], device=model.device)

    NewtonManager.register_state_force_callback(add_weight)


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
        gravity=(0.0, 0.0, 0.0),  # see `install_nut_weight`
        physics=NewtonCfg(
            # solver settings of the NIST Factory preset, which threads this nut
            solver_cfg=MJWarpSolverCfg(
                solver="newton",
                integrator="implicitfast",
                njmax=5000,  # a contact surface has many contacts
                nconmax=1000,
                impratio=1.0,
                cone="pyramidal",
                use_mujoco_contacts=False,  # hydroelastic contacts come from Newton's collision pipeline
            ),
            collision_cfg=NewtonCollisionPipelineCfg(sdf_hydroelastic_config=HydroelasticSDFCfg()),
            num_substeps=args_cli.substeps,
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
        cfg.scene.robot = cfg.robot
        super().__init__(cfg, **kwargs)
        self.robot = self.scene["robot"]
        self.finger_ids = self.robot.find_joints("panda_finger.*")[0]
        self.twist_requests = args_cli.twists
        self.restart_motion()

    def _setup_scene(self):
        pass

    # MARK: scripted motion

    def restart_motion(self):
        self.step_count = 0
        self.queue = list(self.START)
        self.phase, self.phase_t = None, 0.0
        self.yaw, self.finger = YAW_GRASP, FINGER_OPEN
        self.xy, self.height = NUT_PICK_POS, NUT_REST_HEIGHT + 0.07
        self.xy_correction, self.yaw_correction, self.height_correction = np.zeros(2), 0.0, 0.0
        self.twists_done = 0

    def nut_pose(self) -> tuple[np.ndarray, float, float]:
        """xy [m], height above the bolt origin [m] and yaw [rad] of the nut, read from the Newton state."""
        q = NewtonManager.get_state_0().body_q.numpy()[nut_body()]
        x, y, z, w = q[3:]
        return q[:2].copy(), float(q[2]) - BOLT_POS[2], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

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
        self.step_count += 1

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


def main():
    install_builder_hook()
    env = NutThreadingEnv(NutThreadingEnvCfg())
    install_nut_weight()
    env.reset()
    print("[INFO]: Setup complete...", flush=True)

    yaw_prev, turned = NUT_YAW, 0.0
    while simulation_app.is_running():
        env._pre_physics_step(None)
        env._apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=True)
        env.scene.update(dt=env.physics_dt)

        nut_xy, height, yaw = env.nut_pose()
        turned += (yaw - yaw_prev + math.pi) % (2 * math.pi) - math.pi
        yaw_prev = yaw
        if env.step_count % 30 == 0:
            q = env.robot.data.joint_pos.torch[0]
            finger = q[env.finger_ids[0]].item()
            print(
                f"step {env.step_count:4d} [{env.phase_name:9s}] twists={env.twists_done}"
                f" nut turned={math.degrees(turned):+7.1f} deg down={(NUT_PLACE_HEIGHT - height) * 1000:+.3f} mm"
                f" xy_err={(nut_xy[0] - BOLT_POS[0]) * 1000:+.2f},{(nut_xy[1] - BOLT_POS[1]) * 1000:+.2f} mm"
                f" finger={finger * 1000:.2f} mm (command {env.finger * 1000:.2f})"
                f" wrist joint={math.degrees(q[6].item()):+.0f} deg",
                flush=True,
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
