# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Action term which moves the arm with :class:`~tacex.controllers.CartesianImpedanceTracker`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils.configclass import configclass

from tacex.controllers import CartesianImpedanceTracker, CartesianImpedanceTrackerCfg
from tacex.utils.newton_workspace_vis import NewtonWorkspaceVis
from tacex.workspace_limits import limit_tilt

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class CartesianImpedanceAction(ActionTerm):
    """Actions are pose changes of the controlled frame, optionally followed by stiffness scales.

    Once per env step the target is set to the *measured* pose plus the pose change (root frame), then the tracker
    follows it on every physics step. With variable stiffness, one more action per group of
    :attr:`CartesianImpedanceActionCfg.stiffness_groups` scales the default stiffness of the axes in the group by
    ``stiffness_range ** action``, so e.g. x/y and z can differ. The result is limited to the stiffness limits of the
    tracker; the damping stays critical.

    With :attr:`CartesianImpedanceActionCfg.ema_factor` below 1, the pose actions are smoothed with an exponential
    moving average over the env steps. Observe them with :func:`last_action`, otherwise the filter state is hidden
    from the policy.

    The target can be restricted to a box (:attr:`CartesianImpedanceActionCfg.target_bounds`) and to a tilt against
    the downward direction (:attr:`CartesianImpedanceActionCfg.max_tilt`).

    With :attr:`CartesianImpedanceActionCfg.unidirectional_yaw` the yaw action only turns clockwise. With
    :attr:`CartesianImpedanceActionCfg.yaw_joint_margin` the yaw stops before the wrist joint reaches its limit.

    All actions are clamped to [-1, 1]. The joint PD gains of the controlled joints are set to zero.
    """

    cfg: CartesianImpedanceActionCfg

    def __init__(self, cfg: CartesianImpedanceActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        joint_ids, _ = self._asset.find_joints(cfg.tracker.joint_names)
        zero = torch.zeros(self.num_envs, len(joint_ids), device=self.device)
        self._asset.write_joint_stiffness_to_sim_index(stiffness=zero, joint_ids=joint_ids)
        self._asset.write_joint_damping_to_sim_index(damping=zero, joint_ids=joint_ids)

        axes = [axis for group in cfg.stiffness_groups for axis in group]
        if not set(axes) <= set(range(6)) or len(axes) != len(set(axes)):
            raise ValueError(f"stiffness_groups must use each axis index 0-5 at most once, got {cfg.stiffness_groups}.")

        self.tracker = CartesianImpedanceTracker(self._asset, cfg.tracker)
        # index of the wrist joint within the controlled joints and within all joints
        if cfg.yaw_joint_margin is not None:
            wrist_id = self._asset.find_joints(cfg.yaw_joint_name)[0][0]
            self._wrist_ids = (joint_ids.index(wrist_id), wrist_id)
        self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._smoothed_pose_actions = torch.zeros(self.num_envs, 6, device=self.device)
        self._previous_pose_actions = torch.zeros(self.num_envs, 6, device=self.device)
        # per env sums of the commanded stiffness over the episode, over all steps and over those in ``stiffness_phase``
        self._stiffness_sum = torch.zeros(self.num_envs, 2, 6, device=self.device)
        self._stiffness_steps = torch.zeros(self.num_envs, 2, device=self.device)
        self._workspace_vis = None
        has_box = cfg.target_bounds is not None or cfg.tracker.workspace_limits is not None
        if has_box and cfg.newton_workspace_checkbox is not None:
            self._workspace_vis = NewtonWorkspaceVis(cfg.newton_workspace_checkbox)

    @property
    def action_dim(self) -> int:
        return 6 if self.cfg.stiffness_range is None else 6 + len(self.cfg.stiffness_groups)

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """Position change [m], rotation vector [rad] and, with variable stiffness, the stiffness scales."""
        return self._processed_actions

    @property
    def smoothed_pose_actions(self) -> torch.Tensor:
        """Pose actions which are executed, in [-1, 1]."""
        return self._smoothed_pose_actions

    @property
    def previous_pose_actions(self) -> torch.Tensor:
        """Pose actions which were executed in the step before, in [-1, 1]."""
        return self._previous_pose_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        clamped = actions.clamp(-1.0, 1.0)
        self._previous_pose_actions[:] = self._smoothed_pose_actions
        self._smoothed_pose_actions.lerp_(clamped[:, :6], self.cfg.ema_factor)
        self._processed_actions[:, :3] = self._smoothed_pose_actions[:, :3] * self.cfg.position_scale
        self._processed_actions[:, 3:6] = self._smoothed_pose_actions[:, 3:6] * self.cfg.rotation_scale

        if self.cfg.unidirectional_yaw:
            # map [-1, 1] -> [0, -1] as in the 2.x Factory task, on a copy so that observations and penalties are unchanged
            hold = self.cfg.yaw_hold_below
            yaw = -((self._smoothed_pose_actions[:, 5] - hold) / (1.0 - hold)).clamp(0.0, 1.0)
            self._processed_actions[:, 5] = yaw * self.cfg.rotation_scale
        if self.cfg.yaw_joint_margin is not None:
            self._processed_actions[:, 5] *= self._yaw_scale(self._processed_actions[:, 5])

        pos, quat = self.tracker.ee_pose_b
        rot_vec = self._processed_actions[:, 3:6]
        angle = rot_vec.norm(dim=-1)
        axis = rot_vec / angle.clamp_min(1e-9).unsqueeze(-1)
        delta_quat = math_utils.quat_from_angle_axis(angle, axis)
        target_pos = pos + self._processed_actions[:, :3]
        target_quat = math_utils.quat_mul(delta_quat, quat)
        lower = upper = None
        if self.cfg.target_bounds is not None:
            center = self.cfg.target_center(self._env)
            lower, upper = (center + center.new_tensor(bound) for bound in self.cfg.target_bounds)
            target_pos = target_pos.clamp(lower, upper)
        if self._workspace_vis is not None:
            self._update_workspace_vis(lower, upper)
        if self.cfg.max_tilt is not None:
            target_quat = limit_tilt(target_quat, self.cfg.max_tilt)
        self.tracker.set_target(target_pos, target_quat)

        if self.cfg.stiffness_range is not None:
            self._processed_actions[:, 6:] = self.cfg.stiffness_range ** clamped[:, 6:]
            scales = torch.ones(self.num_envs, 6, device=self.device)
            for i, axes in enumerate(self.cfg.stiffness_groups):
                scales[:, list(axes)] = self._processed_actions[:, 6 + i : 7 + i]
            default = [self.cfg.tracker.translational_stiffness] * 3 + [self.cfg.tracker.rotational_stiffness] * 3
            self.tracker.set_gains(scales * torch.tensor(default, device=self.device))
            self._record_stiffness()

    def _yaw_scale(self, yaw: torch.Tensor) -> torch.Tensor:
        """Factor in [0, 1] on the yaw change which fades it out towards the wrist joint limit it turns to."""
        column, joint_id = self._wrist_ids
        # sign of the joint motion which turns the frame by ``yaw``, about the root z axis
        direction = yaw * self.tracker._jacobian_b()[:, 5, column]
        position = self._asset.data.joint_pos.torch[:, joint_id]
        limits = self._asset.data.soft_joint_pos_limits.torch[:, joint_id]
        room = torch.where(direction > 0.0, limits[:, 1] - position, position - limits[:, 0])
        return ((room - self.cfg.yaw_joint_margin) / self.cfg.yaw_joint_fade).clamp(0.0, 1.0)

    def _record_stiffness(self) -> None:
        phase = self.cfg.stiffness_phase
        in_phase = torch.zeros(self.num_envs, device=self.device) if phase is None else phase(self._env).float()
        weight = torch.stack((torch.ones_like(in_phase), in_phase), dim=-1)
        self._stiffness_sum += weight.unsqueeze(-1) * self.tracker.stiffness_target.unsqueeze(1)
        self._stiffness_steps += weight

    def mean_stiffness(self, env_ids: Sequence[int]) -> dict[str, float]:
        """Commanded stiffness of every group, averaged over the current episodes of ``env_ids`` [N/m, Nm/rad].

        ``<axes>`` is the mean over all steps and ``<axes>_phase`` the one over the steps in
        :attr:`CartesianImpedanceActionCfg.stiffness_phase`. Without any such step the entry is left out.
        Empty with fixed stiffness.
        """
        if self.cfg.stiffness_range is None:
            return {}
        sums, steps = self._stiffness_sum[env_ids].sum(dim=0), self._stiffness_steps[env_ids].sum(dim=0)
        means = {}
        for phase, suffix in enumerate(("", "_phase")):
            if steps[phase] == 0:
                continue
            for axes in self.cfg.stiffness_groups:
                name = "".join(("x", "y", "z", "rx", "ry", "rz")[axis] for axis in axes)
                means[name + suffix] = (sums[phase, list(axes)].mean() / steps[phase]).item()
        return means

    def _update_workspace_vis(self, lower: torch.Tensor | None, upper: torch.Tensor | None) -> None:
        """Draws where targets can be: the target bounds, restricted to the workspace limits of the tracker.

        The tracker enforces its limits on every target, so they also apply where the bounds reach beyond them.
        """
        root_pose_w = self._asset.data.root_pose_w.torch
        limits = self.cfg.tracker.workspace_limits
        if limits is not None:
            low, high = (root_pose_w.new_tensor(corner) for corner in (limits.pos_min, limits.pos_max))
            # clamping both corners also gives the right (flat) box if the bounds are completely outside the limits
            lower = low if lower is None else lower.clamp(low, high)
            upper = high if upper is None else upper.clamp(low, high)
        self._workspace_vis.update(lower, upper, root_pose_w)

    def apply_actions(self) -> None:
        self.tracker.apply(self._env.physics_dt)

    def reset(self, env_ids: Sequence[int] | None = None, env_mask=None) -> None:
        if env_mask is not None:
            env_ids = env_mask.nonzero().flatten()
        env_ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[env_ids] = 0.0
        self._smoothed_pose_actions[env_ids] = 0.0
        self._previous_pose_actions[env_ids] = 0.0
        self._stiffness_sum[env_ids] = 0.0
        self._stiffness_steps[env_ids] = 0.0
        self.tracker.reset(env_ids)


def last_action(env: ManagerBasedEnv) -> torch.Tensor:
    """The last actions, with the pose actions of a smoothing arm action replaced by the executed ones."""
    actions = env.action_manager.action.clone()
    start = 0
    for name, dim in zip(env.action_manager.active_terms, env.action_manager.action_term_dim):
        term = env.action_manager.get_term(name)
        if isinstance(term, CartesianImpedanceAction) and term.cfg.ema_factor < 1.0:
            actions[:, start : start + 6] = term.smoothed_pose_actions
        start += dim
    return actions


def previous_action(env: ManagerBasedEnv) -> torch.Tensor:
    """The actions of the step before :func:`last_action`, with the pose actions replaced in the same way."""
    actions = env.action_manager.prev_action.clone()
    start = 0
    for name, dim in zip(env.action_manager.active_terms, env.action_manager.action_term_dim):
        term = env.action_manager.get_term(name)
        if isinstance(term, CartesianImpedanceAction) and term.cfg.ema_factor < 1.0:
            actions[:, start : start + 6] = term.previous_pose_actions
        start += dim
    return actions


@configclass
class CartesianImpedanceActionCfg(ActionTermCfg):
    """Configuration of :class:`CartesianImpedanceAction`."""

    class_type: type[ActionTerm] = CartesianImpedanceAction

    tracker: CartesianImpedanceTrackerCfg = CartesianImpedanceTrackerCfg()
    """Controller. Disable its gravity compensation if the robot's gravity is compensated by the simulation."""

    position_scale: float = 0.02
    """Position change for an action of 1 [m]."""

    rotation_scale: float = 0.097
    """Rotation for an action of 1 [rad]."""

    unidirectional_yaw: bool = False
    """Map the yaw action (rotation about the root z axis) from [-1, 1] to [0, -1] times :attr:`rotation_scale`.

    The frame can then only turn clockwise, seen from above, or hold its yaw. An action of 0 turns at half speed, so
    that an untrained policy already screws in. A deployed policy needs the same mapping.
    """

    yaw_joint_margin: float | None = None
    """If set, the yaw change is 0 while :attr:`yaw_joint_name` is closer than this to the limit it turns to [rad].

    Turning back is not affected. A deployed policy needs the same limit.
    """

    yaw_joint_fade: float = 0.2
    """Joint range before :attr:`yaw_joint_margin` over which the yaw change fades out [rad]."""

    yaw_joint_name: str = "panda_joint7"
    """Joint which mainly turns the controlled frame about the root z axis with the gripper pointing down."""

    yaw_hold_below: float = -1.0
    """With :attr:`unidirectional_yaw`, yaw actions up to this value hold the yaw, in [-1, 1).

    The turning speed rises linearly from here to an action of 1. At -1 only an action of -1 holds, which a policy rarely
    reaches. A deployed policy needs the same value.
    """

    stiffness_phase: Callable[[ManagerBasedEnv], torch.Tensor] | None = None
    """Marks per env the steps whose stiffness is averaged separately, see :meth:`CartesianImpedanceAction.mean_stiffness`."""

    ema_factor: float = 1.0
    """Weight of the new pose action in the exponential moving average, in (0, 1]. 1 disables the smoothing.

    The time constant is ``-step_dt / ln(1 - ema_factor)``. Stiffness actions are not affected, the tracker already
    smooths gain changes.
    """

    stiffness_range: float | None = None
    """If set, the stiffness is part of the actions, in [default / range, default * range]."""

    stiffness_groups: tuple[tuple[int, ...], ...] = ((0, 1, 2), (3, 4, 5))
    """Axes which share one stiffness action each, as indices into (x, y, z, rx, ry, rz) of the root frame.

    ``((0, 1), (2,), (3, 4, 5))`` gives three stiffness actions: x and y together, z alone, and the three rotations
    together. The order of the groups is the order of the actions after the 6 pose actions. Axes in no group keep their
    default stiffness; an axis must not appear twice. The default has one translational and one rotational action."""

    target_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    """Lower and upper limit of the target position relative to :attr:`target_center` [m], in the root frame."""

    target_center: Callable[[ManagerBasedEnv], torch.Tensor] | None = None
    """Centre of :attr:`target_bounds` in the root frame, shape (num_envs, 3). Required with the bounds."""

    max_tilt: float | None = None
    """Limit of the angle between the z axis of the target and -z of the root frame [rad]."""

    newton_workspace_checkbox: bool | None = False
    """Initial state of the "Show Workspace" checkbox in Newton viewers. None: no checkbox.

    Only used with :attr:`target_bounds` or :attr:`CartesianImpedanceTrackerCfg.workspace_limits`.
    """
