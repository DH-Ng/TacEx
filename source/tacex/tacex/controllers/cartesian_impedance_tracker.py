# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils

from ..workspace_limits import clip_ee_target, workspace_excess

if TYPE_CHECKING:
    from isaaclab.assets import Articulation

    from .cartesian_impedance_tracker_cfg import CartesianImpedanceTrackerCfg


class CartesianImpedanceTracker:
    """Batched Cartesian impedance control, mirroring franky's ``CartesianImpedanceTracker``.

    Follows franky's control law with ``use_operational_space=False``: a spring-damper wrench on the clipped pose
    error, mapped to joint torques with the transposed Jacobian, followed by a torque rate limit. Target, gains and
    errors are expressed in the robot root frame.

    Differences to franky: no Coriolis compensation, friction compensation, joint limit repulsion or signal filters.

    Call :meth:`apply` once per physics step, before ``write_data_to_sim``.
    """

    def __init__(self, robot: Articulation, cfg: CartesianImpedanceTrackerCfg) -> None:
        self.robot = robot
        self.cfg = cfg
        self._initialized = False

    def _init_buffers(self) -> None:
        """Creates the buffers on first use, since they need the initialized articulation (after ``sim.reset()``)."""
        if self._initialized:
            return
        robot, cfg = self.robot, self.cfg
        num_envs, device = robot.num_instances, robot.device

        body_ids, _ = robot.find_bodies(cfg.ee_body_name)
        self._body_idx = body_ids[0]
        self.joint_ids, _ = robot.find_joints(cfg.joint_names)
        # For a fixed base robot, the jacobian has no row for the root body and no columns for the 6 base DoFs.
        self._jacobi_body_idx = self._body_idx - 1 if robot.is_fixed_base else self._body_idx
        dof_offset = 0 if robot.is_fixed_base else 6
        self._dof_ids = [i + dof_offset for i in self.joint_ids]

        for name in ("joint_stiffness", "joint_damping"):
            if getattr(robot.data, name).torch[:, self.joint_ids].abs().max() > 0:
                raise ValueError(f"The controlled joints have a non-zero {name}. Set it to 0 in the actuator config.")

        self._offset_pos = torch.tensor(cfg.ee_offset_pos, device=device).repeat(num_envs, 1)
        self._offset_rot = torch.tensor(cfg.ee_offset_rot, device=device).repeat(num_envs, 1)
        stiffness = [cfg.translational_stiffness] * 3 + [cfg.rotational_stiffness] * 3
        self._default_stiffness = torch.tensor(stiffness, device=device, dtype=torch.float32)

        self._target_pos = torch.zeros(num_envs, 3, device=device)
        self._target_quat = torch.zeros(num_envs, 4, device=device)
        self._target_quat[:, 3] = 1.0
        self._stiffness = self._default_stiffness.repeat(num_envs, 1)
        self._stiffness_target = self._stiffness.clone()
        self._damping = 2.0 * self._stiffness.sqrt()
        self._damping_target = self._damping.clone()
        self._auto_damping = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._torque = torch.zeros(num_envs, len(self.joint_ids), device=device)
        # envs without a target hold the pose they have at the next call of apply()
        self._has_target = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.workspace_violation = torch.zeros(num_envs, dtype=torch.bool, device=device)
        """True: the last target of the env was outside :attr:`cfg.workspace_limits`."""
        self._initialized = True

    """
    Public API
    """

    @property
    def ee_pose_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Pose (pos, quat) of the controlled frame in the robot root frame."""
        self._init_buffers()
        body_pose_w = self.robot.data.body_pose_w.torch[:, self._body_idx]
        root_pose_w = self.robot.data.root_pose_w.torch
        pos, quat = math_utils.subtract_frame_transforms(
            root_pose_w[:, :3], root_pose_w[:, 3:], body_pose_w[:, :3], body_pose_w[:, 3:]
        )
        return math_utils.combine_frame_transforms(pos, quat, self._offset_pos, self._offset_rot)

    @property
    def workspace_excess(self) -> tuple[torch.Tensor, torch.Tensor]:
        """How far the measured pose is outside :attr:`cfg.workspace_limits`: position [m] and tilt [rad], see
        :func:`~tacex.workspace_limits.workspace_excess`. Zeros without limits."""
        pos, quat = self.ee_pose_b
        if self.cfg.workspace_limits is None:
            return torch.zeros_like(pos[:, 0]), torch.zeros_like(pos[:, 0])
        return workspace_excess(pos, quat, self.cfg.workspace_limits)

    def set_target(self, pos: torch.Tensor, quat: torch.Tensor, env_ids: Sequence[int] | None = None) -> None:
        """Set the target pose (root frame, quaternion as x, y, z, w) of the given envs.

        With :attr:`cfg.workspace_limits`, the target is clipped to the workspace first.
        """
        self._init_buffers()
        env_ids = slice(None) if env_ids is None else env_ids
        limits = self.cfg.workspace_limits
        if limits is not None:
            current_pos = None if limits.max_pos_step is None else self.ee_pose_b[0][env_ids]
            pos, quat, violated = clip_ee_target(pos, quat, limits, current_pos)
            self.workspace_violation[env_ids] = violated
        self._target_pos[env_ids] = pos
        self._target_quat[env_ids] = quat
        self._has_target[env_ids] = True

    def set_gains(
        self, stiffness: torch.Tensor, damping: torch.Tensor | None = None, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set per-axis gains (x, y, z, rx, ry, rz). They are smoothed over :attr:`cfg.gains_time_constant`.

        The stiffness is clamped per axis to :attr:`cfg.translational_stiffness_limits` and
        :attr:`cfg.rotational_stiffness_limits`. If ``damping`` is None, the current stiffness is critically damped.
        """
        self._init_buffers()
        stiffness = torch.cat(
            (
                stiffness[..., :3].clamp(*self.cfg.translational_stiffness_limits),
                stiffness[..., 3:].clamp(*self.cfg.rotational_stiffness_limits),
            ),
            dim=-1,
        )
        env_ids = slice(None) if env_ids is None else env_ids
        self._stiffness_target[env_ids] = stiffness
        self._auto_damping[env_ids] = damping is None
        if damping is not None:
            self._damping_target[env_ids] = damping

    @property
    def stiffness_target(self) -> torch.Tensor:
        """Commanded stiffness after the limits, shape (num_envs, 6) [N/m, Nm/rad]."""
        self._init_buffers()
        return self._stiffness_target

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Restore the default gains and hold the pose the robot has at the next call of :meth:`apply`."""
        self._init_buffers()
        env_ids = slice(None) if env_ids is None else env_ids
        self._has_target[env_ids] = False
        self.workspace_violation[env_ids] = False
        self._stiffness[env_ids] = self._default_stiffness
        self._stiffness_target[env_ids] = self._default_stiffness
        self._damping[env_ids] = 2.0 * self._default_stiffness.sqrt()
        self._auto_damping[env_ids] = True
        self._torque[env_ids] = 0.0

    def apply(self, dt: float) -> None:
        """Compute the joint torques and set them as effort targets of the robot.

        Args:
            dt: Physics time step [s].
        """
        self._init_buffers()
        data = self.robot.data
        ee_pos, ee_quat = self.ee_pose_b

        hold = (~self._has_target).unsqueeze(-1)
        self._target_pos = torch.where(hold, ee_pos, self._target_pos)
        self._target_quat = torch.where(hold, ee_quat, self._target_quat)
        self._has_target[:] = True

        # smooth gain changes
        alpha = 1.0 - math.exp(-dt / self.cfg.gains_time_constant)
        self._stiffness += alpha * (self._stiffness_target - self._stiffness)
        critical = 2.0 * self._stiffness.clamp_min(0.0).sqrt()
        damping_target = torch.where(self._auto_damping.unsqueeze(-1), critical, self._damping_target)
        self._damping += alpha * (damping_target - self._damping)

        # pose error (current - target) in the root frame, clipped per axis
        pos_clip, rot_clip = self.cfg.translational_error_clip, self.cfg.rotational_error_clip
        pos_error = (ee_pos - self._target_pos).clamp(-pos_clip, pos_clip)
        rot_to_target = math_utils.quat_mul(self._target_quat, math_utils.quat_inv(ee_quat))
        rot_error = (-math_utils.axis_angle_from_quat(rot_to_target)).clamp(-rot_clip, rot_clip)

        jacobian = self._jacobian_b()
        joint_vel = data.joint_vel.torch[:, self.joint_ids]
        twist = torch.einsum("nij,nj->ni", jacobian, joint_vel)
        wrench = -self._stiffness * torch.cat((pos_error, rot_error), dim=-1) - self._damping * twist
        torque = torch.einsum("nij,ni->nj", jacobian, wrench)

        if self.cfg.nullspace_stiffness > 0.0:
            posture_error = data.default_joint_pos.torch[:, self.joint_ids] - data.joint_pos.torch[:, self.joint_ids]
            stiffness = self.cfg.nullspace_stiffness
            posture = stiffness * posture_error - 2.0 * math.sqrt(stiffness) * joint_vel
            # kinematic projector (I - J^+ J)
            task_part = torch.einsum("nij,nj->ni", jacobian, posture)
            torque += posture - torch.einsum("nij,nj->ni", torch.linalg.pinv(jacobian), task_part)

        # rate limit (on the torque without gravity, as on the real robot)
        max_delta = self.cfg.max_torque_rate * dt
        self._torque += (torque - self._torque).clamp(-max_delta, max_delta)

        command = self._torque
        if self.cfg.gravity_compensation:
            command = command + data.gravity_compensation_forces.torch[:, self._dof_ids]
        self.robot.set_joint_effort_target_index(target=command, joint_ids=self.joint_ids)

    """
    Helpers
    """

    def _jacobian_b(self) -> torch.Tensor:
        """Jacobian of the controlled frame in the robot root frame, shape (num_envs, 6, num_joints)."""
        data = self.robot.data
        jacobian = data.body_link_jacobian_w.torch[:, self._jacobi_body_idx][:, :, self._dof_ids]
        base_rot = math_utils.matrix_from_quat(math_utils.quat_inv(data.root_quat_w.torch))
        linear = torch.bmm(base_rot, jacobian[:, :3])
        angular = torch.bmm(base_rot, jacobian[:, 3:])
        # account for the offset of the controlled frame: v_ee = v_body + w x r (r = offset in the root frame)
        body_quat_w = data.body_pose_w.torch[:, self._body_idx, 3:]
        offset_b = torch.bmm(base_rot, math_utils.quat_apply(body_quat_w, self._offset_pos).unsqueeze(-1)).squeeze(-1)
        linear = linear - torch.bmm(math_utils.skew_symmetric_matrix(offset_b), angular)
        return torch.cat((linear, angular), dim=1)
