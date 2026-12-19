# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Insertion with the part already grasped: the Isaac Lab 2.x Factory task design on the NIST env.

Scene, physics backends and arm actions come from :class:`~.env_cfg.AssemblyEnvCfg`.
The parts are the 2.x Factory peg and hole, on a small plate instead of the NIST board (see :mod:`~.factory_assets`).
Reset, observations (asymmetric actor-critic, no tactile signal yet), rewards differ from Factory tasks.

Our task is more difficult:
- we allow tilt (in factory locked upright and only allows yaw)
- start offset (x,y) from hole is +- 5cm instead of +-2cm
"""

from __future__ import annotations

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.contrib.nist import assembly_keypoints as kpts
from isaaclab_tasks.contrib.nist import mdp as nist_mdp
from isaaclab_tasks.contrib.nist.assembly_profile_cfg import (
    AssemblyProfileCfg,
    IncrementalSegmentCfg,
    UniformYawCfg,
)
from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset
from isaaclab_tasks.contrib.nist.reset_env_cfg import ACCUMULATOR_RESET, PANDA_HAND, SCENE_RESET
from isaaclab_tasks.contrib.nist.utils.sampling import SamplerCfg, UniformSamplingStrategyCfg
from isaaclab_tasks.utils import PresetCfg

from tacex.utils.live_plot_windows import LivePlotWindows

from . import factory_assets as parts
from . import insertion_mdp as mdp
from .actions import CartesianImpedanceActionCfg, last_action
from .env_cfg import AssemblyEnvCfg

_DEFAULT_ASSEMBLY = "rod_insert_8mm"
"""NIST assembly whose peg keypoints (also those of the Factory peg) fill the presets of the base env."""

# Fixed-asset height fraction for which different bonuses are rewarded (see individual tasks).
_INSERTED_HEIGHT = 0.001
"""Success: height above the assembled pose [m]."""
_ENGAGED_HEIGHT = 0.0225
"""Engaged: height above the assembled pose [m] (90 % of the 25 mm deep hole)."""

_DEAD_END_HEIGHT_OFFSET = 0.02
"""When tool below goal ``hole + _DEAD_END_HEIGHT_OFFSET`` and held asset too far away from hole,
then this counts as dead-end position."""

_TOO_FAR_AWAY_THRESHOLD = 0.005
"""Min. distance to goal that counts as dead-end position, i.e. the xy distance between held asset and goal."""


_HOLE_NOISE_STD = 0.001
"""Error of the estimated hole position per axis [m]."""
_TARGET_BOUNDS = ((-0.05, -0.05, 0.01), (0.05, 0.05, 0.09))
"""Box of the impedance target around the estimated hole tip [m]. Reset poses are inside the box."""
_MAX_TILT = math.radians(10.0)
"""Limit of the gripper tilt of the impedance target [rad]."""
_HELD_TILT = 0.0
"""Largest tilt of the part in the gripper at reset [rad]. 0 while the actor cannot observe it (no tactile signal yet);
keep it below :data:`_MAX_TILT`, so that the gripper can correct it."""

_EE = SceneEntityCfg("robot", body_names="TCP")
_ARM = SceneEntityCfg("robot", joint_names="panda_joint.*")
_HELD = SceneEntityCfg("held_asset")
_FIXED = SceneEntityCfg("fixed_asset")


class Rod8MMKeyPointsCfg:
    geometry_origin: Offset = Offset(pos=(0.0, 0.0, 0.025))
    grasp_point: Offset = Offset(
        pos=(0.0, 0.0, 0.055)
    )  # instead of (0.0, 0.0, 0.035), cause we want top of peg to be in the middle of gelpad and sensor case is big
    center_axis_bottom: Offset = Offset(pos=(0.0, 0.0, 0.0))
    grasp_diameter: float = 0.008


def _estimated_hole_tip(env):
    return mdp.fixed_position_estimate(env, _FIXED, parts.HOLE_TIP)


@configclass
class InsertionObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """What the real robot knows."""

        ee_pos_rel_fixed = ObsTerm(
            func=mdp.position_relative_to_fixed_asset,
            params={"ee_cfg": _EE, "fixed_cfg": _FIXED, "fixed_offset": parts.HOLE_TIP},
        )
        ee_quat = ObsTerm(func=mdp.body_orientation, params={"asset_cfg": _EE})
        ee_velocity = ObsTerm(
            func=nist_mdp.asset_link_velocity_in_root_asset_frame,
            params={"target_asset_cfg": _EE, "root_asset_cfg": SceneEntityCfg("robot")},
        )
        prev_action = ObsTerm(func=last_action)

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged state."""

        ee_pos = ObsTerm(func=mdp.body_position, params={"asset_cfg": _EE})
        ee_quat = ObsTerm(func=mdp.body_orientation, params={"asset_cfg": _EE})
        ee_velocity = ObsTerm(
            func=nist_mdp.asset_link_velocity_in_root_asset_frame,
            params={"target_asset_cfg": _EE, "root_asset_cfg": SceneEntityCfg("robot")},
        )
        joint_pos = ObsTerm(func=nist_mdp.joint_pos, params={"asset_cfg": _ARM})
        held_pos = ObsTerm(func=mdp.asset_position, params={"asset_cfg": _HELD})
        held_pos_rel_fixed = ObsTerm(
            func=mdp.held_position_relative,
            params={"held_cfg": _HELD, "fixed_cfg": _FIXED, "fixed_offset": parts.HOLE_TIP},
        )
        held_quat = ObsTerm(func=mdp.asset_orientation, params={"asset_cfg": _HELD})
        fixed_pos = ObsTerm(func=mdp.asset_position, params={"asset_cfg": _FIXED, "offset": parts.HOLE_TIP})
        fixed_quat = ObsTerm(func=mdp.asset_orientation, params={"asset_cfg": _FIXED})
        prev_action = ObsTerm(func=last_action)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# the reward manager multiplies the weights with the 0.04 s step
_W = 0.25


@configclass
class InsertionRewardsCfg:
    # General movement towards fixed object.
    # keypoint_baseline = RewTerm(func=mdp.keypoint_reward, weight=_W, params={"a": 5.0, "b": 4.0})

    # # Movement to align the assets.
    # keypoint_coarse = RewTerm(func=mdp.keypoint_reward, weight=_W, params={"a": 50.0, "b": 2.0})

    # # Smaller distances for threading or last-inch insertion.
    # keypoint_fine = RewTerm(func=mdp.keypoint_reward, weight=1.5 * _W, params={"a": 100.0, "b": 0.0})

    keypoint_baseline = RewTerm(
        func=mdp.scale_based_keypoint_reward,
        weight=_W,
        params={"scale": 0.04},
    )

    keypoint_coarse = RewTerm(
        func=mdp.scale_based_keypoint_reward,
        weight=_W,
        params={"scale": 0.02},
    )

    keypoint_fine = RewTerm(
        func=mdp.scale_based_keypoint_reward,
        weight=_W,
        params={"scale": 0.01},
    )

    # center over the hole: the keypoint terms give almost no gradient for this above the hole
    alignment = RewTerm(func=mdp.alignment_reward, weight=_W, params={"scale": 0.005})

    # dense progress between the top of the hole and the seated pose
    insertion_depth = RewTerm(
        func=mdp.insertion_depth_reward, weight=_W * 2.0, params={"hole_depth": parts.HOLE_TIP.pos[2]}
    )

    engaged = RewTerm(func=mdp.inserted, weight=_W, params={"height": _ENGAGED_HEIGHT})
    success = RewTerm(func=mdp.inserted, weight=_W * 2.0, params={"height": _INSERTED_HEIGHT})

    # Penalty for entering dead-end zone (zone where it is impossible to achieve task, unless go upwards again)
    dead_end_penalty = RewTerm(
        func=mdp.dead_end_penalty,
        weight=-0.25 * _W,
        params={"dead_end_height_offset": _DEAD_END_HEIGHT_OFFSET, "misaligned_dist": _TOO_FAR_AWAY_THRESHOLD},
    )

    # smooth and small motions, on the executed (smoothed) actions; the Factory env has both with a scale of 0
    action_penalty = RewTerm(func=mdp.action_penalty, weight=-0.01 * _W)
    action_rate_penalty = RewTerm(func=mdp.action_rate_penalty, weight=-0.1 * _W)

    # # Reward for pulling the peg back up when jammed -> encourage agent to recover from bad positions
    # recovery = RewTerm(
    #     func=mdp.height_recovery_reward,
    #     weight=_W * 0,
    #     params={
    #         "dead_end_height_offset": _DEAD_END_HEIGHT_OFFSET,
    #         "misaligned_dist": _TOO_FAR_AWAY_THRESHOLD,
    #         "max_upward_speed": 0.1,
    #     },
    # )


@configclass
class InsertionCurriculumCfg:
    success_rate = CurrTerm(func=mdp.inserted_rate, params={"height": _INSERTED_HEIGHT})
    engaged_rate = CurrTerm(func=mdp.inserted_rate, params={"height": _ENGAGED_HEIGHT})
    final_z = CurrTerm(func=mdp.final_offset, params={"attr": "z_distance"})
    final_xy = CurrTerm(func=mdp.final_offset, params={"attr": "xy_distance"})


def _grasped_reset() -> EventTerm:
    """Gripper above the fixed asset with the part between its closed fingers."""
    ik = {
        "fixed_asset_cfg": _FIXED,
        "fixed_asset_offset": parts.HOLE_TIP,
        # position of the gelpad centre relative to the tip of the fixed asset, gripper pointing down
        "pose_range_b": {
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (0.065, 0.085),
            "roll": (math.pi, math.pi),
            "yaw": (-1.57, 1.57),
        },
        "robot_ik_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"], body_names="TCP"),
        "ik_iterations": (20, 30),
    }
    fingers = SceneEntityCfg("robot", joint_names=["panda_finger_.*"], body_names="TCP")
    scene_terms = SCENE_RESET.params["terms"]
    terms = {"reset_robot": scene_terms["reset_robot"].copy()}
    terms["reset_hole"] = EventTerm(
        func=mdp.reset_hole_on_plate,
        mode="reset",
        params={
            # the NIST ranges reach so close to the robot base that the elbow runs into its limit
            "x": (0.3, 0.7),  # (0.5, 0.6)
            "y": (-0.2, 0.2),  # (-0.1, 0.1)
            "height": parts.TABLE_HEIGHT + parts.PLATE_THICKNESS,
            "flange_thickness": parts.HOLE_FLANGE_THICKNESS,
        },
    )
    terms["reset_end_effector"] = EventTerm(func=nist_mdp.reset_end_effector_around_asset, mode="reset", params=ik)
    terms["reset_held_asset"] = EventTerm(
        func=mdp.reset_held_asset_between_fingers,
        mode="reset",
        params={
            "ee_cfg": _EE,
            "held_asset_cfg": _HELD,
            "held_asset_grasp_point": Rod8MMKeyPointsCfg.grasp_point,
            "gripper_grasp_quat": PANDA_HAND.gripper_center_grasp_point,
            "position_range": {
                "x": (-0.003, 0.003),
                "z": (-0.003, 0.003),
            },  # "x": (-0.0075, 0.0075), "z": (-0.005, 0.005)
            "tilt_range": (-_HELD_TILT, _HELD_TILT),
        },
    )
    terms["grasp"] = EventTerm(
        func=nist_mdp.grasp_held_asset,
        mode="reset",
        params={
            "robot_cfg": fingers,
            "held_asset_diameter": Rod8MMKeyPointsCfg.grasp_diameter,
            "flexible_angle": False,
        },
    )
    return EventTerm(func=nist_mdp.ChainedResetTerms, mode="reset", params={"terms": terms})


def _banked_reset() -> EventTerm:
    """Sample :func:`_grasped_reset` states once and reset from that bank.

    The inverse kinematics of the reset costs about as much for one env as for all, and some env resets on almost every
    step. The NIST bank also drops the states in which parts overlap.
    """
    params = dict(ACCUMULATOR_RESET.params)
    params.update(
        reset_term=_grasped_reset(),
        state_table_size=4096,
        state_tag_names_bind=None,
        state_tag_indices_bind=None,
        sampling=SamplerCfg(strategies=[UniformSamplingStrategyCfg(weight=1.0)], eps=0.0),
        report=False,
    )
    return EventTerm(func=ACCUMULATOR_RESET.func, mode="reset", params=params)


def _set_default_preset(node, name: str) -> None:
    """Make ``name`` the default of every preset in ``node`` which offers it."""
    if isinstance(node, dict):
        children = node.values()
    elif isinstance(node, (list, tuple)):
        children = node
    elif hasattr(node, "__dataclass_fields__"):
        if isinstance(node, PresetCfg) and hasattr(node, name):
            node.default = getattr(node, name)
        children = vars(node).values()
    else:
        return
    for child in children:
        _set_default_preset(child, name)


@configclass
class InsertionEnvCfg(AssemblyEnvCfg):
    """Insertion of a grasped part with the Franka with GelSight Mini gripper."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 10.0
        # one scene instead of the NIST preset with one per assembly
        self.scene = self.scene.rod_insert_8mm
        self.scene.num_envs = 512
        self.scene.fixed_asset = parts.FACTORY_HOLE_8MM_CFG
        self.scene.held_asset = parts.FACTORY_PEG_8MM_CFG
        self.scene.nistboard = parts.PlateCfg()
        x, y, z = self.scene.table.init_state.pos
        self.scene.table = self.scene.table.replace(
            init_state=self.scene.table.init_state.replace(pos=(x, y, z + parts.TABLE_HEIGHT))
        )

        self.observations = InsertionObservationsCfg()
        self.rewards = InsertionRewardsCfg()
        self.curriculum = InsertionCurriculumCfg()

        self.events.reset_strategies = _banked_reset()
        # after the reset from the bank, which restores positions but not commands
        self.events.close_gripper = EventTerm(
            func=mdp.close_gripper,
            mode="reset",
            params={"robot_cfg": SceneEntityCfg("robot", joint_names=["panda_finger_.*"])},
        )
        self.events.fixed_position_noise = EventTerm(
            func=mdp.reset_fixed_position_noise, mode="reset", params={"noise_std": _HOLE_NOISE_STD}
        )
        # floating plot windows in the Newton GL viewer, does nothing without it
        self.events.live_plot_windows = EventTerm(
            func=LivePlotWindows, mode="interval", interval_range_s=(0.0, 0.0), params={}
        )
        # keep the arm near the hole and the gripper about upright (not for the joint_pos actions)
        for action in vars(self.actions.arm_action).values():
            if isinstance(action, CartesianImpedanceActionCfg):
                action.target_bounds = _TARGET_BOUNDS
                action.target_center = _estimated_hole_tip
                action.max_tilt = _MAX_TILT
        # full gravity from the start
        self.events.variable_gravity = None
        # the gripper stays closed
        self.actions.gripper_action = None
        # the episode goes on after success, as in the 2.x task, to maintain stable "inserted" state
        self.terminations.success = None
        self.terminations.progress_context.params["success_threshold"] = _INSERTED_HEIGHT
        # assembled pose and insertion path of the Factory hole
        self.terminations.progress_context.params["assembly_profile"] = AssemblyProfileCfg(
            segments=[
                IncrementalSegmentCfg(
                    start_sampler=UniformYawCfg(),
                    start_pose=kpts.HOLE_8MM.inserted_peg_base_offset,
                    distance=parts.HOLE_TIP.pos,
                )
            ]
        )

        _set_default_preset(self, _DEFAULT_ASSEMBLY)

    def play_mode(self) -> None:
        self.scene.num_envs = 128
