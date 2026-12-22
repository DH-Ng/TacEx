# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Reward terms of the grasped assembly tasks. They use the poses of the ``progress_context`` term, which defines the
assembled pose.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

from .actions import last_action, previous_action

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def scale_based_keypoint_reward(
    env: ManagerBasedRLEnv, scale: float = 0.03, num_keypoints: int = 4, length: float = 0.15
):
    """Reward: ``r(d) = e^{-d / s}``, where ``s`` is the scale.
    Smaller scale makes the reward fall off faster.

    Useful way to pick a scale: choose meaningful distance ``d`` and the reward ``q`` you want there,
    then solve ``s = -d/ln(q)``.

    Can choose scale from the largest XY offset (e.g. when bounds [-0.05, 0.05]
    the farthest corner is d_max = sqrt(0.05^2 + 0.05^2) = 0.071 m).
    If reward should be 0.1 at that corner, then scale = d_max / ln(10) which is approx. 0.031 -> so scale 0.03.

    We use this reward and not the factory keypoint_reward functions, because we have a bigger distance from the goal
    than the default factory env's at the start of an episode.
    """

    context = env.termination_manager.get_term_cfg("progress_context").func

    # Current poses during the episode
    held_pos, held_quat = context.held_asset_offset.apply(context.held_asset)
    goal_pos, goal_quat = context.profile.assembled_offset.apply(context.fixed_asset)

    offsets = torch.zeros(num_keypoints, 3, device=env.device)
    offsets[:, 2] = (torch.linspace(0.0, 1.0, num_keypoints, device=env.device) - 0.5) * length
    offsets = offsets.expand(env.num_envs, -1, -1)
    held = held_pos.unsqueeze(1) + math_utils.quat_apply(held_quat.unsqueeze(1).expand(-1, num_keypoints, -1), offsets)
    goal = goal_pos.unsqueeze(1) + math_utils.quat_apply(goal_quat.unsqueeze(1).expand(-1, num_keypoints, -1), offsets)
    dist = (held - goal).norm(dim=-1).mean(dim=-1)

    return torch.exp(-dist / scale)


def keypoint_reward(
    env: ManagerBasedRLEnv, a: float, b: float, num_keypoints: int = 4, length: float = 0.15
) -> torch.Tensor:
    """Squashed mean distance between keypoints on the axes of the held asset and of its assembled pose.

    Like Factory Env's.
    """
    context = env.termination_manager.get_term_cfg("progress_context").func

    # Current poses during the episode
    held_pos, held_quat = context.held_asset_offset.apply(context.held_asset)
    goal_pos, goal_quat = context.profile.assembled_offset.apply(context.fixed_asset)

    offsets = torch.zeros(num_keypoints, 3, device=env.device)
    offsets[:, 2] = (torch.linspace(0.0, 1.0, num_keypoints, device=env.device) - 0.5) * length
    offsets = offsets.expand(env.num_envs, -1, -1)
    held = held_pos.unsqueeze(1) + math_utils.quat_apply(held_quat.unsqueeze(1).expand(-1, num_keypoints, -1), offsets)
    goal = goal_pos.unsqueeze(1) + math_utils.quat_apply(goal_quat.unsqueeze(1).expand(-1, num_keypoints, -1), offsets)
    dist = (held - goal).norm(dim=-1).mean(dim=-1)
    return 1.0 / (torch.exp(a * dist) + b + torch.exp(-a * dist))


def action_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """L2 norm of the executed actions, as in the Factory env."""
    return last_action(env).norm(dim=-1)


def action_rate_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """L2 norm of the change of the executed actions over one step, as in the Factory env."""
    return (last_action(env) - previous_action(env)).norm(dim=-1)


def alignment_reward(env: ManagerBasedRLEnv, scale: float = 0.005, hole_depth: float = 0.025, fade: float = 0.02):
    """Reward for being centred over the hole, ``e^{-xy / scale}``, fading out with the height above its top.

    The keypoint distance hardly changes with the sideways offset while the part is still above the hole.
    """
    context = env.termination_manager.get_term_cfg("progress_context").func
    above_top = (context.z_distance - hole_depth).clamp_min(0.0)
    return torch.exp(-context.xy_distance / scale - above_top / fade)


def insertion_depth_reward(env: ManagerBasedRLEnv, hole_depth: float = 0.025):
    """Share of the hole depth which the centred part has passed, 0 at the top and 1 at the assembled pose."""
    context = env.termination_manager.get_term_cfg("progress_context").func
    return context.position_centered * (1.0 - context.z_distance / hole_depth).clamp(0.0, 1.0)


def thread_progress_reward(env: ManagerBasedRLEnv, settle_height: float, full_height: float) -> torch.Tensor:
    """Share of the way which a centred part has gone from where it settles by itself to ``full_height``, both above
    assembled.

    For screwing: a nut which is only put on rests at ``settle_height`` and gets 0, it only gets lower by turning.
    """
    context = env.termination_manager.get_term_cfg("progress_context").func
    progress = (settle_height - context.z_distance) / (settle_height - full_height)
    return context.position_centered * progress.clamp(0.0, 1.0)


def inserted(env: ManagerBasedRLEnv, height: float) -> torch.Tensor:
    """1 if the held asset is centred and less than ``height`` above its assembled pose."""
    context = env.termination_manager.get_term_cfg("progress_context").func
    return (context.position_centered & (context.z_distance < height)).float()


def dead_end_penalty(env: ManagerBasedRLEnv, dead_end_height_offset: float, misaligned_dist: float):
    """1 if the agent is in an unrecoverable state, else 0."""

    context = env.termination_manager.get_term_cfg("progress_context").func

    # 1. Get current positions
    held_pos, _ = context.held_asset_offset.apply(context.held_asset)
    goal_pos, _ = context.profile.assembled_offset.apply(context.fixed_asset)

    # 2. Define the 'Point of No Return' height
    # Example: peg needs to be at least 1cm above the goal when peg is 1.5cm long.
    # Otherwise, peg is too low and misalginment cannot be fixed (unless goes upwards again)
    dead_end_height = goal_pos[:, 2] + dead_end_height_offset

    # 3. Calculate XY distance (ignore Z)
    xy_dist = torch.norm(held_pos[:, :2] - goal_pos[:, :2], dim=-1)

    # 4. Condition: Too low AND too far away
    # Threshold should be (slightly?) larger than the hole radius
    too_low = held_pos[:, 2] < dead_end_height
    too_far = xy_dist > misaligned_dist  # Example: 2cm away from center

    failed = too_low & too_far

    return failed.float()


def height_recovery_reward(
    env: ManagerBasedRLEnv,
    dead_end_height_offset: float,
    misaligned_dist: float,
    max_upward_speed: float = 0.1,
):
    """Reward for moving peg upwards, when in dead_end zone (i.e. area where task cannot be achieved).

    Returns value in range [0,1]:
    1 at max_upward_speed or when its faster, 0 when its outside the dead_end zone.
    """

    context = env.termination_manager.get_term_cfg("progress_context").func

    held_pos, _ = context.held_asset_offset.apply(context.held_asset)
    goal_pos, _ = context.profile.assembled_offset.apply(context.fixed_asset)

    dead_end_height = goal_pos[:, 2] + dead_end_height_offset
    xy_dist = torch.norm(held_pos[:, :2] - goal_pos[:, :2], dim=-1)

    recover = (held_pos[:, 2] < dead_end_height) & (xy_dist > misaligned_dist)

    # Assumes held_asset exposes world-frame root linear velocity.
    vz = context.held_asset.data.root_lin_vel_w[:, 2]
    upward_reward = torch.clamp(vz, min=0.0, max=max_upward_speed) / max_upward_speed

    return torch.where(recover, upward_reward, 0.0)
