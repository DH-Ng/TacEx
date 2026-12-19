# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Observation terms of the grasped assembly tasks, all in the robot root frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from .events import _fixed_position_noise

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset


def _in_root(env: ManagerBasedRLEnv, pos_w: torch.Tensor, quat_w: torch.Tensor | None = None):
    root = env.scene["robot"].data
    return math_utils.subtract_frame_transforms(root.root_pos_w.torch, root.root_quat_w.torch, pos_w, quat_w)


def body_position(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return _in_root(env, env.scene[asset_cfg.name].data.body_link_pos_w.torch[:, asset_cfg.body_ids].view(-1, 3))[0]


def body_orientation(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    pos_w = data.body_link_pos_w.torch[:, asset_cfg.body_ids].view(-1, 3)
    quat_w = data.body_link_quat_w.torch[:, asset_cfg.body_ids].view(-1, 4)
    return _in_root(env, pos_w, quat_w)[1]


def asset_position(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, offset: Offset | None = None) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    pos_w = asset.data.root_pos_w.torch if offset is None else offset.apply(asset)[0]
    return _in_root(env, pos_w)[0]


def asset_orientation(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    return _in_root(env, data.root_pos_w.torch, data.root_quat_w.torch)[1]


def held_position_relative(
    env: ManagerBasedRLEnv,
    held_cfg: SceneEntityCfg,
    held_offset: Offset,
    fixed_cfg: SceneEntityCfg,
    fixed_offset: Offset,
) -> torch.Tensor:
    return asset_position(env, held_cfg, held_offset) - asset_position(env, fixed_cfg, fixed_offset)


def fixed_position_estimate(env: ManagerBasedRLEnv, fixed_cfg: SceneEntityCfg, fixed_offset: Offset) -> torch.Tensor:
    """Position of the tip of the fixed asset as the robot knows it, see :func:`reset_fixed_position_noise`."""
    return asset_position(env, fixed_cfg, fixed_offset) + _fixed_position_noise(env)


def position_relative_to_fixed_asset(
    env: ManagerBasedRLEnv, ee_cfg: SceneEntityCfg, fixed_cfg: SceneEntityCfg, fixed_offset: Offset
) -> torch.Tensor:
    """End-effector position relative to the estimated tip of the fixed asset."""
    return body_position(env, ee_cfg) - fixed_position_estimate(env, fixed_cfg, fixed_offset)
