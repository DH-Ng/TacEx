# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Reaching task with Cartesian impedance control and optional random pushes on the end effector."""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils

from tacex.controllers import CartesianImpedanceTracker

from .franka_reach_env import ReachEnv
from .franka_reach_env_cfg import ReachImpedanceEnvCfg


class ReachImpedanceEnv(ReachEnv):
    """:class:`ReachEnv` with the arm moved by :class:`CartesianImpedanceTracker`.

    Quaternions are in (x, y, z, w) order.
    """

    cfg: ReachImpedanceEnvCfg

    def __init__(self, cfg: ReachImpedanceEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.tracker = CartesianImpedanceTracker(self._robot, self.cfg.controller)

        # remaining time of the current push, or until the next one
        self._push_time_left = torch.zeros(self.num_envs, device=self.device)
        self.pushing = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        """True: the env is being pushed."""
        self.push_wrench_w = torch.zeros(self.num_envs, 6, device=self.device)
        """Force [N] and torque [Nm] of the current push, in the world frame."""

    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions[:] = self.actions
        self.actions[:] = actions
        self.processed_actions[:] = actions.clamp(-1.0, 1.0) * self._action_scale

        # target = measured pose + pose change (root frame)
        pos, quat = self.tracker.ee_pose_b
        rot_vec = self.processed_actions[:, 3:6]
        angle = rot_vec.norm(dim=-1)
        axis = rot_vec / angle.clamp_min(1e-9).unsqueeze(-1)
        delta_quat = math_utils.quat_from_angle_axis(angle, axis)
        self.tracker.set_target(pos + self.processed_actions[:, :3], math_utils.quat_mul(delta_quat, quat))

        if self.cfg.pushes.enabled:
            self._update_pushes()

    def _get_observations(self) -> dict:
        obs = super()._get_observations()["policy"]
        # pose error to the goal (root frame), so that the policy does not have to learn the forward kinematics
        pos, quat = self.tracker.ee_pose_b
        goal_pos, goal_quat = self.pose_command_b[:, :3], self.pose_command_b[:, 3:]
        delta_quat = math_utils.quat_unique(math_utils.quat_mul(goal_quat, math_utils.quat_inv(quat)))
        rot_error = math_utils.axis_angle_from_quat(delta_quat)
        return {"policy": torch.cat((obs, goal_pos - pos, rot_error), dim=1)}

    def _apply_action(self):
        self.tracker.apply(self.physics_dt)
        # the fingers are not controlled by the tracker: hold them open
        self._robot.set_joint_position_target_index(
            target=self._robot.data.default_joint_pos.torch[:, self._finger_joint_ids],
            joint_ids=self._finger_joint_ids,
        )

    def _reset_idx(self, env_ids: torch.Tensor):
        super()._reset_idx(env_ids)
        self.tracker.reset(env_ids)
        # the wrench itself is cleared by the articulation reset
        self.pushing[env_ids] = False
        self.push_wrench_w[env_ids] = 0.0
        self._push_time_left[env_ids] = self._sample(self.cfg.pushes.interval_range_s, len(env_ids))

    """
    Pushes
    """

    def _update_pushes(self):
        """Starts and ends pushes, once per env step."""
        cfg = self.cfg.pushes
        self._push_time_left -= self.step_dt
        env_ids = (self._push_time_left <= 0.0).nonzero().flatten()
        if len(env_ids) == 0:
            return

        starting = ~self.pushing[env_ids]
        self.pushing[env_ids] = starting
        num = len(env_ids)
        self._push_time_left[env_ids] = torch.where(
            starting, self._sample(cfg.duration_range_s, num), self._sample(cfg.interval_range_s, num)
        )
        wrench = torch.cat((self._sample_vectors(cfg.force_range, num), self._sample_vectors(cfg.torque_range, num)), 1)
        self.push_wrench_w[env_ids] = wrench * starting.unsqueeze(-1)

        self._robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self.push_wrench_w[env_ids, None, :3],
            torques=self.push_wrench_w[env_ids, None, 3:],
            body_ids=[self._body_idx],
            env_ids=env_ids,
            is_global=True,
        )

    def _sample(self, value_range: tuple[float, float], num: int) -> torch.Tensor:
        return torch.empty(num, device=self.device).uniform_(*value_range)

    def _sample_vectors(self, magnitude_range: tuple[float, float], num: int) -> torch.Tensor:
        """Vectors with a uniformly random direction and a magnitude in the range."""
        direction = torch.nn.functional.normalize(torch.randn(num, 3, device=self.device), dim=-1)
        return direction * self._sample(magnitude_range, num).unsqueeze(-1)
