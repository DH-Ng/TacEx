# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Threading of the Factory M16 nut onto its bolt (2 mm pitch).

The nut starts above the bolt. The wrist cannot turn endlessly, so the goal is the start of the thread, not a tight nut.
"""

from __future__ import annotations

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.nist import assembly_keypoints as kpts
from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset

from .. import mdp
from ..assets import factory_assets as parts
from .grasped_env_cfg import GraspedEnvCfg, GraspedTaskCfg

_PITCH = kpts.NUT_M16.screw_ratio
_TIP_Z = kpts.BOLT_M16.bolt_tip_offset.pos[2]
_SCREWED_HEIGHT = 0.25 * _PITCH
"""Height of a nut which is screwed on well, 3 mm below the bolt tip [m]."""
_2X_SUCCESS_HEIGHT = 0.625 * _PITCH
"""Success depth of the 2.x Factory task, 2.25 mm below the bolt tip [m]."""

NUT_THREAD_TASK = GraspedTaskCfg(
    assembly="nut_thread_m16",
    fixed_asset=parts.FACTORY_BOLT_M16_CFG,
    held_asset=parts.FACTORY_NUT_M16_CFG,
    tip=kpts.BOLT_M16.bolt_tip_offset,
    # the nut settles about 2.2 mm below the tip without turning, success (2.5 mm below) needs the thread to catch
    assembled=Offset(pos=(0.0, 0.0, _TIP_Z - 1.75 * _PITCH)),
    held_origin=kpts.NUT_M16.center_axis_bottom,
    # near the top of the nut, turned to grip two of its flats
    grasp_point=Offset(pos=(0.0, 0.0, 0.022), quat=kpts.NUT_M16.grasp_point.quat),
    grasp_diameter=kpts.NUT_M16.grasp_diameter,
    # the wrist turns about 270 deg, which does not bring the nut to the screwed height in most episodes
    inserted_height=0.5 * _PITCH,
    engaged_height=0.75 * _PITCH,
    dead_end_height=1.2 * _PITCH,
    # the whole way is a few millimeters
    keypoint_scales=(0.02, 0.005, 0.001),
    start_xy=0.02,
    start_z=(0.015, 0.022),
    target_z=(-0.01, 0.05),
    # screwing in turns the gripper clockwise (yaw down), this leaves the wrist most of a turn
    start_yaw=(2.1, 2.9),
    episode_length_s=30.0,
    # random yaw actions cancel out, the policy would not find the turning
    unidirectional_yaw=True,
    # turning for a whole episode is more than the wrist has, the arm then twists and drops the nut
    yaw_joint_margin=0.1,
    yaw_hold_below=-0.8,
)


@configclass
class NutThreadEnvCfg(GraspedEnvCfg):
    task: GraspedTaskCfg = NUT_THREAD_TASK

    def __post_init__(self) -> None:
        super().__post_init__()
        # dense reward for screwing, the other terms hardly change between a nut which is put on and a screwed one
        # it goes on beyond success, so that screwing further still pays
        self.rewards.thread_progress = RewTerm(
            func=mdp.thread_progress_reward,
            weight=0.8,
            params={
                # the nut settles about 2.2 mm below the tip
                "settle_height": self.task.depth - 0.0022,
                "full_height": 0.0,
            },
        )
        # a second bonus on top of success
        self.rewards.screwed = RewTerm(func=mdp.inserted, weight=0.5, params={"height": _SCREWED_HEIGHT})
        # logged only, rewards and success do not use it
        self.curriculum.success_rate_2x_depth = CurrTerm(func=mdp.inserted_rate, params={"height": _2X_SUCCESS_HEIGHT})
        self.curriculum.screwed_rate = CurrTerm(func=mdp.inserted_rate, params={"height": _SCREWED_HEIGHT})
