# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Assembly with the part already grasped: the Isaac Lab 2.x Factory task design on the NIST env.

Scene, physics backends and arm actions come from :class:`~..env_cfg.AssemblyEnvCfg`. The parts are the 2.x Factory
ones, on a small plate instead of the NIST board (see :mod:`~..assets.factory_assets`). Reset, observations (asymmetric
actor-critic, no tactile signal yet) and rewards differ from the Factory tasks.

What differs between the tasks is in :class:`GraspedTaskCfg`, one per ``*_env_cfg.py``.
"""

from __future__ import annotations

import math
from dataclasses import MISSING

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.nist import mdp as nist_mdp
from isaaclab_tasks.contrib.nist.assembly_profile_cfg import (
    AssemblyProfileCfg,
    IncrementalSegmentCfg,
    UniformYawCfg,
)
from isaaclab_tasks.contrib.nist.reset_env_cfg import ACCUMULATOR_RESET, PANDA_HAND, SCENE_RESET
from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset
from isaaclab_tasks.contrib.nist.utils.sampling import SamplerCfg, UniformSamplingStrategyCfg
from isaaclab_tasks.utils import PresetCfg

from tacex.utils.live_plot_windows import LivePlotWindows

from .. import mdp
from ..assets import factory_assets as parts
from ..env_cfg import AssemblyEnvCfg
from ..mdp import CartesianImpedanceActionCfg, last_action

_TOO_FAR_AWAY_THRESHOLD = 0.005
"""Sideways distance to the goal above which a low part counts as in a dead end [m]."""
_FIXED_NOISE_STD = 0.001
"""Error of the estimated fixed asset position per axis [m]."""
_TARGET_XY = 0.05
"""Sideways half width of the box of the impedance target around the estimated tip [m]."""
_MAX_TILT = math.radians(10.0)
"""Limit of the gripper tilt of the impedance target [rad]."""
_HELD_TILT = 0.0
"""Largest tilt of the part in the gripper at reset [rad]. 0 while the actor cannot observe it (no tactile signal yet);
keep it below :data:`_MAX_TILT`, so that the gripper can correct it."""

_EE = SceneEntityCfg("robot", body_names="TCP")
_ARM = SceneEntityCfg("robot", joint_names="panda_joint.*")
_HELD = SceneEntityCfg("held_asset")
_FIXED = SceneEntityCfg("fixed_asset")


@configclass
class GraspedTaskCfg:
    """What differs between the tasks. Heights are above the assembled pose, offsets in the frame of their asset."""

    assembly: str = MISSING
    """Preset of the NIST env which the task builds on, e.g. ``"gear_mesh_medium"``."""
    fixed_asset: RigidObjectCfg = MISSING
    held_asset: RigidObjectCfg = MISSING
    seated_assets: dict[str, RigidObjectCfg] = {}
    """Further parts which sit on the fixed asset from the start, by their name in the scene. Their origin is its one."""
    fixed_lift: float = 0.0
    """Height of the origin of the fixed asset above the plate [m]."""

    tip: Offset = MISSING
    """Point of the fixed asset where the held part arrives. The policy knows its position with a small error."""
    assembled: Offset = MISSING
    """Pose on the fixed asset which ``held_origin`` has in the assembled state."""
    held_origin: Offset = MISSING
    """Point of the held asset which is compared with ``assembled``."""
    grasp_point: Offset = MISSING
    """Pose of the held asset at the centre between the gelpads."""
    grasp_diameter: float = MISSING
    grasp_jitter_z: float = 0.003
    """Largest offset of the part along the gripper axis at reset [m]."""
    tilt_change_interval_s: tuple[float, float] | None = None
    """Give the part a new in-hand tilt during the episode, after a random time in this range [s]. None: the tilt stays
    as at reset. Needs a tilt range at reset, see :func:`~..mdp.change_held_tilt`."""

    inserted_height: float = MISSING
    """Success: height of a centred part [m]."""
    engaged_height: float = MISSING
    """Bonus: height of a centred part [m]."""
    dead_end_height: float = MISSING
    """Below this height an off-centre part cannot be brought in anymore without lifting it [m]."""
    keypoint_scales: tuple[float, float, float] = (0.04, 0.02, 0.01)
    """Fall-off of the three keypoint rewards [m]."""

    start_xy: float = 0.05
    """Largest sideways offset of the gelpad centre from the tip at reset, per axis [m]."""
    start_z: tuple[float, float] = MISSING
    """Height of the gelpad centre above the tip at reset [m]."""
    start_yaw: tuple[float, float] = (-1.57, 1.57)
    """Yaw of the gripper at reset in the world [rad]."""
    fixed_yaw: tuple[float, float] = (-math.pi, math.pi)
    """Yaw of the plate with the fixed asset [rad]."""
    target_z: tuple[float, float] = MISSING
    """Height range of the impedance target relative to the estimated tip [m]."""
    episode_length_s: float = 10.0
    gelpad_timeconst: float = 0.015
    """Newton only: contact time constant [s] of the gelpads, larger is softer. The same for all parts: 0.015 holds peg,
    gear and nut (1.1-1.4 mm indentation, PhysX gets 2.5 mm), 0.02-0.03 drops a part in some envs. The PhysX gelpads get
    their compliance from the material in the USD."""
    gelpad_friction: float = 1.5
    """Newton only: sliding friction coefficient of the gelpads."""
    unidirectional_yaw: bool = False
    """Let the impedance actions only turn the gripper clockwise, for screwing in."""
    yaw_joint_margin: float | None = None
    """Stop the yaw of the impedance actions this far before the wrist joint limit [rad]. None: no stop."""
    yaw_hold_below: float = -1.0
    """With :attr:`unidirectional_yaw`, yaw actions up to this value hold the yaw."""
    nullspace_stiffness: float = 0.0
    """Stiffness of the impedance controller towards the default joint positions in its nullspace [Nm/rad], which keeps
    the elbow in place. 0 disables it."""

    @property
    def depth(self) -> float:
        """Way of the held part from the tip to the assembled pose [m]."""
        return self.tip.pos[2] - self.assembled.pos[2]


def _estimated_tip(env):
    return mdp.fixed_position_estimate(env, _FIXED, env.cfg.task.tip)


def _near_tip(env):
    # a named function, the config cannot be serialized with a ``functools.partial``
    return mdp.near_hole(env, height=env.cfg.task.depth + 0.005)


@configclass
class GraspedObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """What the real robot knows."""

        ee_pos_rel_fixed = ObsTerm(
            func=mdp.position_relative_to_fixed_asset,
            params={"ee_cfg": _EE, "fixed_cfg": _FIXED, "fixed_offset": MISSING},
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
        held_pos = ObsTerm(func=mdp.asset_position, params={"asset_cfg": _HELD, "offset": MISSING})
        held_pos_rel_fixed = ObsTerm(
            func=mdp.held_position_relative,
            params={"held_cfg": _HELD, "held_offset": MISSING, "fixed_cfg": _FIXED, "fixed_offset": MISSING},
        )
        held_quat = ObsTerm(func=mdp.asset_orientation, params={"asset_cfg": _HELD})
        fixed_pos = ObsTerm(func=mdp.asset_position, params={"asset_cfg": _FIXED, "offset": MISSING})
        fixed_quat = ObsTerm(func=mdp.asset_orientation, params={"asset_cfg": _FIXED})
        prev_action = ObsTerm(func=last_action)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# the reward manager multiplies the weights with the 0.04 s step
_W = 0.25


@configclass
class GraspedRewardsCfg:
    # General movement towards fixed object.
    keypoint_baseline = RewTerm(
        func=mdp.scale_based_keypoint_reward,
        weight=_W,
        params={"scale": MISSING},
    )

    keypoint_coarse = RewTerm(
        func=mdp.scale_based_keypoint_reward,
        weight=_W,
        params={"scale": MISSING},
    )

    keypoint_fine = RewTerm(
        func=mdp.scale_based_keypoint_reward,
        weight=_W,
        params={"scale": MISSING},
    )

    # center over the hole: the keypoint terms give almost no gradient for this above the hole
    alignment = RewTerm(func=mdp.alignment_reward, weight=_W, params={"scale": 0.005, "hole_depth": MISSING})

    # dense progress between the top of the hole and the seated pose
    insertion_depth = RewTerm(func=mdp.insertion_depth_reward, weight=_W * 2.0, params={"hole_depth": MISSING})

    engaged = RewTerm(func=mdp.inserted, weight=_W, params={"height": MISSING})
    success = RewTerm(func=mdp.inserted, weight=_W * 2.0, params={"height": MISSING})

    # Penalty for entering dead-end zone (zone where it is impossible to achieve task, unless go upwards again)
    dead_end_penalty = RewTerm(
        func=mdp.dead_end_penalty,
        weight=-0.25 * _W,
        params={"dead_end_height_offset": MISSING, "misaligned_dist": _TOO_FAR_AWAY_THRESHOLD},
    )

    # smooth and small motions, on the executed (smoothed) actions; the Factory env has both with a scale of 0
    action_penalty = RewTerm(func=mdp.action_penalty, weight=-0.01 * _W)
    action_rate_penalty = RewTerm(func=mdp.action_rate_penalty, weight=-0.1 * _W)


@configclass
class GraspedCurriculumCfg:
    success_rate = CurrTerm(func=mdp.inserted_rate, params={"height": MISSING})
    engaged_rate = CurrTerm(func=mdp.inserted_rate, params={"height": MISSING})
    final_z = CurrTerm(func=mdp.final_offset, params={"attr": "z_distance"})
    final_xy = CurrTerm(func=mdp.final_offset, params={"attr": "xy_distance"})
    stiffness = CurrTerm(func=mdp.commanded_stiffness)


def _grasped_reset(task: GraspedTaskCfg) -> EventTerm:
    """Gripper above the fixed asset with the part between its closed fingers."""
    ik = {
        "fixed_asset_cfg": _FIXED,
        "fixed_asset_offset": task.tip,
        # position of the gelpad centre relative to the tip of the fixed asset, gripper pointing down
        "pose_range_b": {
            "x": (-task.start_xy, task.start_xy),
            "y": (-task.start_xy, task.start_xy),
            "z": task.start_z,
            "roll": (math.pi, math.pi),
            "yaw": task.start_yaw,
        },
        "robot_ik_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"], body_names="TCP"),
        "ik_iterations": (20, 30),
    }
    fingers = SceneEntityCfg("robot", joint_names=["panda_finger_.*"], body_names="TCP")
    scene_terms = SCENE_RESET.params["terms"]
    terms = {"reset_robot": scene_terms["reset_robot"].copy()}
    terms["reset_fixed"] = EventTerm(
        func=mdp.reset_fixed_on_plate,
        mode="reset",
        params={
            # the NIST ranges reach so close to the robot base that the elbow runs into its limit
            "x": (0.3, 0.7),  # (0.5, 0.6)
            "y": (-0.2, 0.2),  # (-0.1, 0.1)
            "height": parts.TABLE_HEIGHT + parts.PLATE_THICKNESS,
            "lift": task.fixed_lift,
            "yaw": task.fixed_yaw,
            "seated_assets": tuple(task.seated_assets),
        },
    )
    terms["reset_end_effector"] = EventTerm(func=nist_mdp.reset_end_effector_around_asset, mode="reset", params=ik)
    terms["reset_held_asset"] = EventTerm(
        func=mdp.reset_held_asset_between_fingers,
        mode="reset",
        params={
            "ee_cfg": _EE,
            "held_asset_cfg": _HELD,
            "held_asset_grasp_point": task.grasp_point,
            "gripper_grasp_quat": PANDA_HAND.gripper_center_grasp_point,
            "position_range": {
                "x": (-0.003, 0.003),
                "z": (-task.grasp_jitter_z, task.grasp_jitter_z),
            },  # "x": (-0.0075, 0.0075), "z": (-0.005, 0.005)
            "tilt_range": (-_HELD_TILT, _HELD_TILT),
        },
    )
    terms["grasp"] = EventTerm(
        func=nist_mdp.grasp_held_asset,
        mode="reset",
        params={
            "robot_cfg": fingers,
            "held_asset_diameter": task.grasp_diameter,
            "flexible_angle": False,
        },
    )
    return EventTerm(func=nist_mdp.ChainedResetTerms, mode="reset", params={"terms": terms})


def _banked_reset(task: GraspedTaskCfg) -> EventTerm:
    """Sample :func:`_grasped_reset` states once and reset from that bank.

    The inverse kinematics of the reset costs about as much for one env as for all, and some env resets on almost every
    step. The NIST bank also drops the states in which parts overlap.
    """
    params = dict(ACCUMULATOR_RESET.params)
    params.update(
        reset_term=_grasped_reset(task),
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
class GraspedEnvCfg(AssemblyEnvCfg):
    """Assembly of a grasped part with the Franka with GelSight Mini gripper. Subclasses set :attr:`task`."""

    task: GraspedTaskCfg = MISSING

    def __post_init__(self) -> None:
        super().__post_init__()
        task = self.task
        self.episode_length_s = task.episode_length_s
        # one scene instead of the NIST preset with one per assembly
        self.scene = getattr(self.scene, task.assembly)
        self.scene.num_envs = 512
        self.scene.fixed_asset = task.fixed_asset
        self.scene.held_asset = task.held_asset
        for name, asset in task.seated_assets.items():
            setattr(self.scene, name, asset)
        self.scene.nistboard = parts.PlateCfg()
        x, y, z = self.scene.table.init_state.pos
        self.scene.table = self.scene.table.replace(
            init_state=self.scene.table.init_state.replace(pos=(x, y, z + parts.TABLE_HEIGHT))
        )

        self.observations = GraspedObservationsCfg()
        self.rewards = GraspedRewardsCfg()
        self.curriculum = GraspedCurriculumCfg()
        self._set_task_params()

        self.events.reset_strategies = _banked_reset(task)
        # after the reset from the bank, which restores positions but not commands
        self.events.close_gripper = EventTerm(
            func=mdp.close_gripper,
            mode="reset",
            params={"robot_cfg": SceneEntityCfg("robot", joint_names=["panda_finger_.*"])},
        )
        # the fitted friction of the real robot is not exact, and it changes e.g. with temperature
        self.events.joint_friction = EventTerm(
            func=mdp.randomize_joint_friction, mode="reset", params={"asset_cfg": _ARM, "scale_range": (0.5, 1.5)}
        )
        # compliant gelpads for Newton, does nothing with PhysX
        self.events.gelpad_compliance = EventTerm(func=mdp.set_gelpad_compliance, mode="reset")
        self.events.fixed_position_noise = EventTerm(
            func=mdp.reset_fixed_position_noise, mode="reset", params={"noise_std": _FIXED_NOISE_STD}
        )
        self.events.tilt_change = EventTerm(
            func=mdp.change_held_tilt,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            params={"ee_cfg": _EE, "held_asset_cfg": _HELD},
        )
        # floating plot windows in the Newton GL viewer, does nothing without it
        self.events.live_plot_windows = EventTerm(
            func=LivePlotWindows, mode="interval", interval_range_s=(0.0, 0.0), params={}
        )
        # keep the arm near the tip and the gripper about upright (not for the joint_pos actions)
        for action in vars(self.actions.arm_action).values():
            if isinstance(action, CartesianImpedanceActionCfg):
                action.target_bounds = (
                    (-_TARGET_XY, -_TARGET_XY, task.target_z[0]),
                    (_TARGET_XY, _TARGET_XY, task.target_z[1]),
                )
                action.target_center = _estimated_tip
                action.max_tilt = _MAX_TILT
                action.unidirectional_yaw = task.unidirectional_yaw
                action.yaw_joint_margin = task.yaw_joint_margin
                action.yaw_hold_below = task.yaw_hold_below
                action.tracker.nullspace_stiffness = task.nullspace_stiffness
                # also log the stiffness at the tip on its own: up to 5 mm above it, where contact happens
                action.stiffness_phase = _near_tip
        # full gravity from the start
        self.events.variable_gravity = None
        # the gripper stays closed
        self.actions.gripper_action = None
        # the episode goes on after success, as in the 2.x task, to maintain stable "inserted" state
        self.terminations.success = None
        context = self.terminations.progress_context.params
        context["success_threshold"] = task.inserted_height
        context["held_asset_offset"] = task.held_origin
        # assembled pose and path of the Factory part
        context["assembly_profile"] = AssemblyProfileCfg(
            segments=[
                IncrementalSegmentCfg(
                    start_sampler=UniformYawCfg(),
                    start_pose=task.assembled,
                    distance=tuple(t - a for t, a in zip(task.tip.pos, task.assembled.pos)),
                )
            ]
        )

        _set_default_preset(self, task.assembly)

    def _set_task_params(self) -> None:
        task = self.task
        obs = self.observations
        obs.policy.ee_pos_rel_fixed.params["fixed_offset"] = task.tip
        obs.critic.held_pos.params["offset"] = task.held_origin
        obs.critic.held_pos_rel_fixed.params.update(held_offset=task.held_origin, fixed_offset=task.tip)
        obs.critic.fixed_pos.params["offset"] = task.tip

        rewards = self.rewards
        keypoints = (rewards.keypoint_baseline, rewards.keypoint_coarse, rewards.keypoint_fine)
        for term, scale in zip(keypoints, task.keypoint_scales):
            term.params["scale"] = scale
        rewards.alignment.params["hole_depth"] = task.depth
        rewards.insertion_depth.params["hole_depth"] = task.depth
        rewards.engaged.params["height"] = task.engaged_height
        rewards.success.params["height"] = task.inserted_height
        rewards.dead_end_penalty.params["dead_end_height_offset"] = task.dead_end_height

        self.curriculum.success_rate.params["height"] = task.inserted_height
        self.curriculum.engaged_rate.params["height"] = task.engaged_height

    def play_mode(self) -> None:
        self.scene.num_envs = 128
