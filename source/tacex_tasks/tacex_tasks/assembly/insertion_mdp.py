# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Reset, observation and reward terms of the insertion task, following the Isaac Lab 2.x Factory task."""

from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from .actions import last_action, previous_action

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset

"""
Reset
"""


def reset_hole_on_plate(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    x: tuple[float, float],
    y: tuple[float, float],
    height: float,
    flange_thickness: float,
) -> None:
    """Place the plate flat at a random yaw and at ``x``, ``y`` in the robot root frame, with the hole on its centre.

    ``height`` is the one of the top face of the plate, the origin of the hole is ``flange_thickness`` above it.
    """
    root = env.scene["robot"].data.default_root_state.torch[env_ids, :3] + env.scene.env_origins[env_ids]
    ranges = torch.tensor([x, y, (-math.pi, math.pi)], device=env.device)
    sample = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(root), 3), device=env.device)

    pos = root.clone()
    pos[:, :2] += sample[:, :2]
    pos[:, 2] += height
    zeros = torch.zeros_like(sample[:, 2])
    quat = math_utils.quat_from_euler_xyz(zeros, zeros, sample[:, 2])

    # the plate keeps the scene name of the NIST board, the reset bank stores its state by that name
    for name, lift in (("nistboard", 0.0), ("fixed_asset", flange_thickness)):
        asset = env.scene[name]
        asset_pos = pos + torch.tensor((0.0, 0.0, lift), device=env.device)
        asset.write_root_pose_to_sim_index(root_pose=torch.cat((asset_pos, quat), dim=1), env_ids=env_ids)
        asset.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros_like(asset.data.root_vel_w.torch[env_ids]), env_ids=env_ids
        )


def reset_held_asset_between_fingers(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    ee_cfg: SceneEntityCfg,
    held_asset_cfg: SceneEntityCfg,
    held_asset_grasp_point: Offset,
    gripper_grasp_quat: Offset,
    position_range: dict[str, tuple[float, float]],
    tilt_range: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Place the held asset at the grasp point.

    ``position_range`` is the in-hand offset in the end-effector frame. ``tilt_range`` is the in-hand rotation [rad]
    about the y axis of the end effector, the finger axis, the only one about which the flat pads let a part rotate.
    """
    robot = env.scene[ee_cfg.name]
    held_asset = env.scene[held_asset_cfg.name]
    ee_pos_w = robot.data.body_link_pos_w.torch[env_ids, ee_cfg.body_ids].view(-1, 3)
    ee_quat_w = robot.data.body_link_quat_w.torch[env_ids, ee_cfg.body_ids].view(-1, 4)

    ranges = torch.tensor([position_range.get(axis, (0.0, 0.0)) for axis in "xyz"], device=env.device)
    offset = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(ee_pos_w), 3), device=env.device)
    grasp_pos_w = ee_pos_w + math_utils.quat_apply(ee_quat_w, offset)
    tilt = math_utils.sample_uniform(tilt_range[0], tilt_range[1], (len(ee_pos_w),), device=env.device)
    zeros = torch.zeros_like(tilt)
    grasp_quat_w = math_utils.quat_mul(
        math_utils.quat_mul(ee_quat_w, math_utils.quat_from_euler_xyz(zeros, tilt, zeros)),
        gripper_grasp_quat.quat_t(env.device).expand(len(ee_pos_w), -1),
    )
    pos_w, quat_w = held_asset_grasp_point.subtract(grasp_pos_w, grasp_quat_w)

    held_asset.write_root_link_pose_to_sim_index(root_pose=torch.cat((pos_w, quat_w), dim=1), env_ids=env_ids)
    held_asset.write_root_com_velocity_to_sim_index(
        root_velocity=torch.zeros_like(held_asset.data.root_vel_w.torch[env_ids]), env_ids=env_ids
    )


def close_gripper(env: ManagerBasedRLEnv, env_ids: torch.Tensor, robot_cfg: SceneEntityCfg) -> None:
    """Command the fingers closed. The task has no gripper action, so the command stays for the whole episode."""
    robot = env.scene[robot_cfg.name]
    num_envs = len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
    target = torch.zeros(num_envs, len(robot_cfg.joint_ids), device=env.device)
    robot.set_joint_position_target_index(target=target, joint_ids=robot_cfg.joint_ids, env_ids=env_ids)


def reset_fixed_position_noise(env: ManagerBasedRLEnv, env_ids: torch.Tensor, noise_std: float) -> None:
    """Sample the error of the estimated fixed asset position, constant during an episode."""
    noise = _fixed_position_noise(env)
    noise[env_ids] = noise_std * torch.randn_like(noise[env_ids])


def _fixed_position_noise(env: ManagerBasedRLEnv) -> torch.Tensor:
    # also needed before the first reset, the observation manager calls the terms to get their sizes
    if not hasattr(env, "_fixed_position_noise"):
        env._fixed_position_noise = torch.zeros(env.num_envs, 3, device=env.device)
    return env._fixed_position_noise


"""
Observations (all in the robot root frame)
"""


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
    env: ManagerBasedRLEnv, held_cfg: SceneEntityCfg, fixed_cfg: SceneEntityCfg, fixed_offset: Offset
) -> torch.Tensor:
    return asset_position(env, held_cfg) - asset_position(env, fixed_cfg, fixed_offset)


def fixed_position_estimate(env: ManagerBasedRLEnv, fixed_cfg: SceneEntityCfg, fixed_offset: Offset) -> torch.Tensor:
    """Position of the tip of the fixed asset as the robot knows it, see :func:`reset_fixed_position_noise`."""
    return asset_position(env, fixed_cfg, fixed_offset) + _fixed_position_noise(env)


def position_relative_to_fixed_asset(
    env: ManagerBasedRLEnv, ee_cfg: SceneEntityCfg, fixed_cfg: SceneEntityCfg, fixed_offset: Offset
) -> torch.Tensor:
    """End-effector position relative to the estimated tip of the fixed asset."""
    return body_position(env, ee_cfg) - fixed_position_estimate(env, fixed_cfg, fixed_offset)


"""
Task Metrics for Logging.
"""


def final_offset(env: ManagerBasedRLEnv, env_ids: Sequence[int], attr: str) -> float:
    """Curriculum term used for logging: the mean offset [m] from the assembled pose of the ending episodes.

    ``attr`` is ``"z_distance"`` (height) or ``"xy_distance"`` (sideways) of the ``progress_context`` term.
    """
    if env.common_step_counter == 0:
        return 0.0
    context = env.termination_manager.get_term_cfg("progress_context").func
    return getattr(context, attr)[env_ids].mean().item()


def inserted_rate(env: ManagerBasedRLEnv, env_ids: Sequence[int], height: float) -> float:
    """Curriculum term used for logging: the share of the ending episodes that end inserted."""
    if env.common_step_counter == 0:
        return 0.0
    return inserted(env, height)[env_ids].mean().item()


"""
Rewards. They use the poses of the ``progress_context`` term, which defines the assembled pose.
"""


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
    """Reward for moving peg upwards, when in dead_end zone (i.e. area where task cannot be achived).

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
