"""Configuration of the direct-workflow Franka reaching task.

Quaternions are in (x, y, z, w) order.
"""

from __future__ import annotations

import math

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_physx.physics import PhysxCfg

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from isaaclab_tasks.utils import PresetCfg

from tacex_assets import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG

# scales the joint velocity limits, e.g. to slow the robot down for the real system
REAL_ROBOT_RELATIVE_DYNAMICS_FACTOR = 1.0

EE_FRAME_MARKER_CFG = FRAME_MARKER_CFG.copy()
EE_FRAME_MARKER_CFG.markers["frame"].scale = (0.05, 0.05, 0.05)


@configclass
class ReachPhysicsCfg(PresetCfg):
    """Physics backend presets: select with ``physics=physx`` or ``physics=newton_mjwarp``.

    Newton does not need Kit/PhysX, so it can be used without ``--extra isaacsim`` (with ``--viz none``).
    """

    physx: PhysxCfg = PhysxCfg(enable_ccd=True)
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=100,
            nconmax=20,
            cone="pyramidal",
            integrator="implicitfast",
            impratio=1,
            update_data_interval=2,
        ),
        num_substeps=2,
        debug_mode=False,
        use_cuda_graph=True,
    )
    default: PhysxCfg = physx


@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    """Franka with a GelSight Mini gripper on a ground plane."""

    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply",
                restitution_combine_mode="multiply",
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
        ),
    )

    light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)),
    )

    # use robot with stiff PD control for better IK tracking
    robot: ArticulationCfg = FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "panda_joint1": 0.0,
                "panda_joint2": -0.569,
                "panda_joint3": 0.0,
                "panda_joint4": -2.810,
                "panda_joint5": 0.0,
                "panda_joint6": 3.037,
                "panda_joint7": 0.741,
                "panda_finger_joint.*": 0.04,
            },
        ),
        actuators={
            "panda_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"],
                joint_effort_limit=87.0,
                stiffness=400.0,
                damping=80.0,
                joint_velocity_limit=2.62 * REAL_ROBOT_RELATIVE_DYNAMICS_FACTOR,
            ),
            "panda_forearm": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]"],
                joint_effort_limit=12.0,
                stiffness=400.0,
                damping=80.0,
                joint_velocity_limit={
                    "panda_joint5": 5.26 * REAL_ROBOT_RELATIVE_DYNAMICS_FACTOR,
                    "panda_joint6": 4.18 * REAL_ROBOT_RELATIVE_DYNAMICS_FACTOR,
                    "panda_joint7": 5.26 * REAL_ROBOT_RELATIVE_DYNAMICS_FACTOR,
                },
            ),
            "panda_hand": ImplicitActuatorCfg(
                joint_names_expr=["panda_finger_joint.*"],
                joint_effort_limit=200.0,
                stiffness=2e3,
                damping=1e2,
                joint_velocity_limit=0.2,
            ),
        },
    )

    # visualizes the end-effector frame
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        debug_vis=True,
        visualizer_cfg=EE_FRAME_MARKER_CFG.replace(prim_path="/Visuals/FrameTransformer"),
        target_frames=[FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/TCP", name="ee_tcp")],
    )


@configclass
class ReachEnvCfg(DirectRLEnvCfg):
    # env
    decimation = 4
    episode_length_s = 12.0
    # relative task-space actions: (dx, dy, dz, droll, dpitch, dyaw)
    action_space = 6
    # joint_pos_rel (9) + joint_vel_rel (9) + pose_command (7) + prev_actions (6)
    observation_space = 31
    state_space = 0

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        physics=ReachPhysicsCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=5.0,
            dynamic_friction=5.0,
            restitution=0.0,
        ),
    )

    # scene
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=10, env_spacing=1.5, replicate_physics=True)

    ik_controller_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls")

    # offset of the controlled frame w.r.t. the TCP body
    ee_pos_offset = (0.0, 0.0, 0.0)
    ee_rot_offset = (0.0, 0.0, 0.0, 1.0)

    # per-dimension scale of the relative pose command: (dx, dy, dz) in m, (droll, dpitch, dyaw) in rad
    action_scale = (0.05, 0.05, 0.05, 0.5, 0.5, 0.5)

    # MARK: reward cfg
    reward_cfg = {
        "ee_pos_tracking": {"weight": -0.2},
        "ee_pos_fine_tracking": {"weight": 0.1, "std": 0.1},
        "ee_orient_tracking": {"weight": -0.1},
        "action_penalty": {"weight": -0.005},
    }

    # goal pose in the robot root frame
    ranges = mdp.UniformPoseCommandCfg.Ranges(
        pos_x=(0.35, 0.65),
        pos_y=(-0.2, 0.2),
        pos_z=(0.15, 0.5),
        roll=(0.0, 0.0),
        pitch=(math.pi, math.pi),
        yaw=(-3.14, 3.14),
    )
