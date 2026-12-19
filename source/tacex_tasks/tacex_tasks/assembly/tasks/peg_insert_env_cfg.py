# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Insertion of the Factory 8 mm peg into its 25 mm deep hole."""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.nist import assembly_keypoints as kpts
from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset

from ..assets import factory_assets as parts
from .grasped_env_cfg import GraspedEnvCfg, GraspedTaskCfg

PEG_INSERT_TASK = GraspedTaskCfg(
    # the NIST assembly with the same keypoints as the Factory peg
    assembly="rod_insert_8mm",
    fixed_asset=parts.FACTORY_HOLE_8MM_CFG,
    held_asset=parts.FACTORY_PEG_8MM_CFG,
    fixed_lift=parts.HOLE_FLANGE_THICKNESS,
    tip=parts.HOLE_TIP,
    assembled=kpts.HOLE_8MM.inserted_peg_base_offset,
    held_origin=Offset(),
    # above the top of the peg: the sensor case is big, the top of the peg is in the middle of the gelpads
    grasp_point=Offset(pos=(0.0, 0.0, 0.055)),
    grasp_diameter=0.008,
    inserted_height=0.001,
    # 90 % of the hole
    engaged_height=0.0225,
    dead_end_height=0.02,
    start_z=(0.065, 0.085),
    target_z=(0.01, 0.09),
)


@configclass
class PegInsertEnvCfg(GraspedEnvCfg):
    task: GraspedTaskCfg = PEG_INSERT_TASK
