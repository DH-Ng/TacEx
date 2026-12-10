# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass

from tacex import TacExUipcRobotCfg
from tacex_assets import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_UIPC_CFG
from tacex_uipc import UipcSimCfg, UipcDeformableObjectCfg, UipcIsaacAttachmentsCfg
from tacex_uipc.sim import UipcIsaacCouplingCfg

from .factory_uipc_tasks_cfg import (
    ASSET_DIR,
    FactoryTask,
    GearMesh,
    NutThread,
    PegInsert,
)

OBS_DIM_CFG = {
    "fingertip_pos": 3,
    "fingertip_pos_rel_fixed": 3,
    "fingertip_quat": 4,
    "ee_linvel": 3,
    "ee_angvel": 3,
}

STATE_DIM_CFG = {
    "fingertip_pos": 3,
    "fingertip_pos_rel_fixed": 3,
    "fingertip_quat": 4,
    "ee_linvel": 3,
    "ee_angvel": 3,
    "joint_pos": 7,
    "held_pos": 3,
    "held_pos_rel_fixed": 3,
    "held_quat": 4,
    "fixed_pos": 3,
    "fixed_quat": 4,
    "task_prop_gains": 6,
    "ema_factor": 1,
    "pos_threshold": 3,
    "rot_threshold": 3,
}


@configclass
class ObsRandCfg:
    fixed_asset_pos = [0.001, 0.001, 0.001]


@configclass
class CtrlCfg:
    ema_factor = 0.2

    # limits (x, y, z) of the position targets, relative to the tip of the fixed asset (fixed_pos_obs_frame)
    pos_action_bounds_low = [-0.05, -0.05, -0.05]
    pos_action_bounds_high = [0.05, 0.05, 0.09]
    rot_action_bounds = [1.0, 1.0, 1.0]

    max_linear_velocity = 0.5  # m/s
    max_angular_velocity = 0.15  # rad/s

    # thresholds to scale our actions
    # maximum 2 cm per policy action when action = 1
    pos_action_threshold = [0.02, 0.02, 0.02]
    # maximum  0.097 rad per policy action when action = 1
    rot_action_threshold = [0.097, 0.097, 0.097]

    reset_joints = [
        1.5178e-03,
        -1.9651e-01,
        -1.4364e-03,
        -1.9761,
        -2.7717e-04,
        1.7796,
        7.8556e-01,
    ]
    # How deep each gelpad is pressed into the held asset by the closed gripper [m]
    grasp_indentation = 0.0005

    reset_task_prop_gains = [300, 300, 300, 20, 20, 20]
    reset_rot_deriv_scale = 10.0
    default_task_prop_gains = [100, 100, 100, 30, 30, 30]

    # Null space parameters.
    default_dof_pos_tensor = [-1.3003, -0.4015, 1.1791, -2.1493, 0.4001, 1.9425, 0.4754]
    kp_null = 10.0
    kd_null = 6.3246


@configclass
class FactoryUipcEnvCfg(DirectRLEnvCfg):
    decimation = 8
    action_space = 6
    # num_*: will be overwritten to correspond to obs_order, state_order.
    observation_space = 21
    state_space = 72
    obs_order: list = [
        "fingertip_pos_rel_fixed",
        "fingertip_quat",
        "ee_linvel",
        "ee_angvel",
    ]
    obs_dim_cfg = OBS_DIM_CFG

    state_order: list = [
        "fingertip_pos",
        "fingertip_quat",
        "ee_linvel",
        "ee_angvel",
        "joint_pos",
        "held_pos",
        "held_pos_rel_fixed",
        "held_quat",
        "fixed_pos",
        "fixed_quat",
    ]
    state_dim_cfg = STATE_DIM_CFG

    task_name: str = "peg_insert"  # peg_insert, gear_mesh, nut_thread
    task: FactoryTask = FactoryTask()
    obs_rand: ObsRandCfg = ObsRandCfg()
    ctrl: CtrlCfg = CtrlCfg()

    episode_length_s = 10.0  # Probably need to override for Real deployment.
    sim: SimulationCfg = SimulationCfg(
        device="cuda:0",
        dt=1 / 120,
        gravity=(0.0, 0.0, -9.81),
        physx=PhysxCfg(
            solver_type=1,
            max_position_iteration_count=192,  # Important to avoid interpenetration.
            max_velocity_iteration_count=1,
            bounce_threshold_velocity=0.2,
            friction_offset_threshold=0.01,
            friction_correlation_distance=0.00625,
            gpu_max_rigid_contact_count=2**23,
            gpu_max_rigid_patch_count=2**23,
            gpu_collision_stack_size=2**28,
            gpu_max_num_partitions=1,  # Important for stable simulation.
            enable_external_forces_every_iteration=True,  # needed for correct forces of the gelpad coupling
        ),
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )

    uipc_sim = UipcSimCfg(
        # logger_level="Info"+
        gravity=(0.0, 0.0, 0.0),
        # ground_height: set in __post_init__ (see `table_height`)
        contact=UipcSimCfg.Contact(
            d_hat=0.0001,
            enable_friction=True,
            default_friction_ratio=0.15,
            default_contact_resistance=100.0,
        ),
        # dt: None = physics dt, which the two-way coupling of the gelpads needs
    )

    table_height: float = 0.0
    """Height of the table top. The UIPC ground is placed there, or lower if the fixed asset can spawn lower
    (see :meth:`__post_init__`)."""

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=128, env_spacing=2.0, clone_in_fabric=False)

    # Use our Franka with GsMini Adapters. The robot creates the UIPC gelpads (see `uipc_objects` below), teleports them
    # along whenever its joint state is written and couples them two-way: the gelpad contact forces act on the fingers.
    robot: TacExUipcRobotCfg = FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_UIPC_CFG.replace(
        prim_path="/World/envs/env_.*/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                "panda_joint1": 0.00871,
                "panda_joint2": -0.10368,
                "panda_joint3": -0.00794,
                "panda_joint4": -1.49139,
                "panda_joint5": -0.00083,
                "panda_joint6": 1.38774,
                "panda_joint7": 0.0,
                "panda_finger_joint2": 0.04,
            },
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        actuators={
            "panda_arm1": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"],
                stiffness=0.0,
                damping=0.0,
                friction=0.0,
                armature=0.0,
                effort_limit_sim=87,
                velocity_limit_sim=124.6,
            ),
            "panda_arm2": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]"],
                stiffness=0.0,
                damping=0.0,
                friction=0.0,
                armature=0.0,
                effort_limit_sim=12,
                velocity_limit_sim=149.5,
            ),
            "panda_hand": ImplicitActuatorCfg(
                joint_names_expr=["panda_finger_joint[1-2]"],
                effort_limit_sim=40.0,
                velocity_limit_sim=0.04,
                stiffness=7500.0,
                damping=173.0,
                friction=0.1,
                armature=0.0,
            ),
        },
    )
    robot.spawn = robot.spawn.replace(
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,  # or False?
            max_depenetration_velocity=5.0,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=3666.0,
            enable_gyroscopic_forces=True,
            solver_position_iteration_count=192,
            solver_velocity_iteration_count=1,
            max_contact_impulse=1e32,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=192,
            solver_velocity_iteration_count=1,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    )

    gelpad_stiffness_per_mass: float = 1.2e8
    """Stiffness of the soft attachment of the gelpads to the sensor cases per vertex mass [1/s^2] (as in the coupling
    demo). Much softer attachments give way under the grip force."""

    coupling: UipcIsaacCouplingCfg | None = UipcIsaacCouplingCfg()
    """Two-way coupling of the gelpads to the fingers. ``None``: one-way, the fingers do not feel the contacts."""

    def __post_init__(self):
        # the ground must not be above any vertex at spawn: the fixed asset can spawn `fixed_asset_init_pos_noise` lower
        # than its init pos, and its mesh reaches a few mm below its origin
        ground = self.table_height
        fixed_asset = getattr(self.task, "fixed_asset", None)
        if fixed_asset is not None:
            ground = min(ground, fixed_asset.init_state.pos[2] - self.task.fixed_asset_init_pos_noise[2] - 0.01)
        self.uipc_sim.ground_height = ground

        self.robot = TacExUipcRobotCfg.from_articulation_cfg(
            self.robot,
            uipc_objects={
                f"gelpad_{side}": UipcDeformableObjectCfg(
                    prim_path=f"gsmini_gelpad_{side}",  # relative to the robot
                    mesh_cfg=None,  # use precomputed mesh
                    constitution_cfg=UipcDeformableObjectCfg.StableNeoHookeanCfg(),
                    constraint_cfg=UipcIsaacAttachmentsCfg(
                        constraint_stiffness_per_mass=self.gelpad_stiffness_per_mass,
                        body_name=f"gelsight_mini_case_{side}",
                        debug_vis=False,
                        compute_attachment_data=True,
                    ),
                )
                for side in ("left", "right")
            },
            coupling=self.coupling,
        )


@configclass
class FactoryUipcTaskPegInsertCfg(FactoryUipcEnvCfg):
    task_name = "peg_insert"
    task = PegInsert()
    episode_length_s = 10.0


@configclass
class FactoryUipcTaskGearMeshCfg(FactoryUipcEnvCfg):
    task_name = "gear_mesh"
    task = GearMesh()
    episode_length_s = 20.0


@configclass
class FactoryUipcTaskNutThreadCfg(FactoryUipcEnvCfg):
    task_name = "nut_thread"
    task = NutThread()
    episode_length_s = 5.0  # 30.0
