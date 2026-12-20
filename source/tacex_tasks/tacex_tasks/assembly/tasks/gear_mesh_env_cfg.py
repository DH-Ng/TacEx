# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Meshing of the Factory medium gear: push it onto its shaft, between the small and the large gear.

The gear is held by a stick on top of its hub.
"""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.nist import assembly_keypoints as kpts
from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset

from ..assets import factory_assets as parts
from .grasped_env_cfg import GraspedEnvCfg, GraspedTaskCfg

# the origins of the base and of all three gears coincide when assembled, the shaft of the medium gear is off centre
_SHAFT_X = kpts.GEAR_BASE.medium_gear_tip_offset.pos[0]

GEAR_MESH_TASK = GraspedTaskCfg(
    assembly="gear_mesh_medium",
    fixed_asset=parts.FACTORY_GEAR_BASE_CFG,
    held_asset=parts.FACTORY_GEAR_MEDIUM_STICK_CFG,
    seated_assets={"small_gear": parts.FACTORY_GEAR_SMALL_CFG, "large_gear": parts.FACTORY_GEAR_LARGE_CFG},
    tip=kpts.GEAR_BASE.medium_gear_tip_offset,
    assembled=kpts.GEAR_BASE.medium_gear_assembled_bottom_offset,
    held_origin=kpts.MEDIUM_GEAR.center_axis_bottom,
    # on the stick above the hub (30 to 55 mm): the sensor cases (16 mm half height) stay clear of the hub, and the
    # cable protectors of the fingers far above the hubs of the other gears
    grasp_point=Offset(pos=(_SHAFT_X, 0.0, 0.048)),
    grasp_jitter_z=0.002,
    # between the flats of the stick
    grasp_diameter=0.016,
    inserted_height=0.001,
    # 90 % of the shaft
    engaged_height=0.018,
    dead_end_height=0.016,
    start_z=(0.055, 0.075),
    target_z=(0.010, 0.090),
    # the fingers have to stay across the row of gears, the other gears are in the way otherwise
    start_yaw=(-0.5, 0.5),
    fixed_yaw=(-0.26, 0.26),
    episode_length_s=20.0,
)


@configclass
class GearMeshEnvCfg(GraspedEnvCfg):
    task: GraspedTaskCfg = GEAR_MESH_TASK

    def __post_init__(self) -> None:
        super().__post_init__()
        # three meshing gears exceed the 400 contacts per env of the NIST preset (about 420 on average seen)
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 700
