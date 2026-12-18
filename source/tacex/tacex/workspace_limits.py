"""Workspace limits for Cartesian end-effector poses, shared by sim and real robot.

A safety box for one robot cell, independent of the task: the table, the walls and fixtures stay where they are, no
matter which policy, teleoperation device or script sends the targets. Positions and orientations are given in the
robot root frame, quaternions as (x, y, z, w).

What it can be used for:

* Keep the hand, gelpads or a wrist camera away from the table and fixtures (:attr:`WorkspaceLimitsCfg.points`).
* Keep the gripper roughly pointing down (:attr:`WorkspaceLimitsCfg.max_tilt`).
* Bound how far a single target can be from the current position (:attr:`WorkspaceLimitsCfg.max_pos_step`).
* Stop a run if the measured pose leaves the workspace (:func:`workspace_excess`).

Why it can be useful:

* Sim2Real: the policy is trained with the same limits which are enforced on the real robot, so it does not meet
  them for the first time on hardware.
* A bad action of an untrained or faulty policy, or a typo in a target, is clipped before it reaches the controller.

Where it is applied: :func:`clip_ee_target` in ``TacExRobot.set_ee_pose_target``, in the Cartesian impedance tracker
of the sim and in the franky tracker of TacEx-Sim2Real. It is off unless a ``workspace_limits`` config is set.

Limits of this module: it clips *targets*, so a compliant or overshooting robot can still leave the box. It only knows
the configured points, not the elbow or the links, and it does not apply to joint targets or blocking motions. It is
not collision checking and does not replace the safety functions of the real robot.

Only depends on torch, so the client of a real robot can use it without Isaac Lab.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

_TILT_TOLERANCE = 1e-4
"""Tilt above the limit [rad] which is not reported as a violation (numerical noise of clipped targets)."""
_POS_TOLERANCE = 1e-5
"""Position correction [m] which is not reported as a violation (numerical noise of clipped targets)."""


@dataclass
class WorkspaceLimitsCfg:
    """Limits of the pose of the controlled frame, in the robot root frame."""

    pos_min: tuple[float, float, float]
    """Lower corner of the allowed box [m]."""

    pos_max: tuple[float, float, float]
    """Upper corner of the allowed box [m]."""

    max_tilt: float | None = None
    """Largest angle between the z axis of the controlled frame and -z of the root frame [rad]. None: not limited."""

    max_pos_step: float | None = None
    """Largest distance between the current position and the target [m]. None: not limited."""

    points: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 0.0),)
    """Points which have to stay inside the box, in the controlled frame [m], e.g. the corners of the gelpads or of a
    wrist camera. The default is only the origin of the frame. The origin is not protected if it is left out."""

    def __post_init__(self):
        if any(low > high for low, high in zip(self.pos_min, self.pos_max, strict=True)):
            raise ValueError(f"pos_min {self.pos_min} must not exceed pos_max {self.pos_max}.")
        if len(self.points) == 0 or any(len(point) != 3 for point in self.points):
            raise ValueError(f"points must be a non-empty sequence of (x, y, z), got {self.points}.")


def limit_tilt(quat: torch.Tensor, max_tilt: float) -> torch.Tensor:
    """Rotate frames whose z axis is more than ``max_tilt`` [rad] away from -z of the parent frame back to it.

    The correction is the shortest rotation, so the yaw stays. ``quat`` (x, y, z, w) has shape (N, 4).
    """
    axis, excess = _tilt_correction(quat, max_tilt)
    half = 0.5 * excess.unsqueeze(-1)
    return _quat_mul(torch.cat((axis * half.sin(), half.cos()), dim=-1), quat)


def clip_ee_target(
    pos: torch.Tensor, quat: torch.Tensor, cfg: WorkspaceLimitsCfg, current_pos: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Restrict target poses to the workspace.

    The tilt is limited first. The position is then shifted as little as possible, so that all
    :attr:`~WorkspaceLimitsCfg.points` are inside the box with that orientation, and moved towards ``current_pos``
    until it is at most :attr:`~WorkspaceLimitsCfg.max_pos_step` away from it. If the robot is outside the box at the
    current position, the result of the step limit can therefore be outside as well, but it is closer to the box.

    Args:
        pos: Target positions, shape (N, 3).
        quat: Target orientations (x, y, z, w), shape (N, 4).
        cfg: The limits.
        current_pos: Current positions, shape (N, 3). Required if ``cfg.max_pos_step`` is set.

    Returns:
        Clipped positions, clipped orientations and a bool tensor of shape (N,) which is True where the requested
        target had a point outside the box or was beyond the tilt limit. Limiting the step size does not count as
        violation.

    Raises:
        ValueError: If a target is not finite, a quaternion is zero, ``current_pos`` is missing or the points do not
            fit into the box with the target orientation.
    """
    quat = _normalize(pos, quat)

    violated = torch.zeros(pos.shape[:-1], dtype=torch.bool, device=pos.device)
    if cfg.max_tilt is not None:
        _, excess = _tilt_correction(quat, cfg.max_tilt)
        violated |= excess > _TILT_TOLERANCE
        quat = limit_tilt(quat, cfg.max_tilt)

    # range of positions for which all points are inside the box
    offsets = _rotate_points(quat, cfg.points)
    low = _const(cfg.pos_min, pos) - offsets.amin(dim=-2)
    high = _const(cfg.pos_max, pos) - offsets.amax(dim=-2)
    # a single point always fits (checking it would only make the GPU wait)
    if len(cfg.points) > 1 and (low > high).any():
        raise ValueError(f"The points {cfg.points} do not fit into the box {cfg.pos_min} - {cfg.pos_max}.")
    clipped_pos = torch.maximum(torch.minimum(pos, high), low)
    violated |= ((clipped_pos - pos).abs() > _POS_TOLERANCE).any(dim=-1)

    if cfg.max_pos_step is not None:
        if current_pos is None:
            raise ValueError("current_pos is required to limit the step size (max_pos_step).")
        step = clipped_pos - current_pos
        scale = (cfg.max_pos_step / step.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)
        clipped_pos = current_pos + scale * step

    return clipped_pos, quat, violated


def workspace_excess(pos: torch.Tensor, quat: torch.Tensor, cfg: WorkspaceLimitsCfg) -> tuple[torch.Tensor, torch.Tensor]:
    """How far poses, e.g. measured ones, are outside the workspace. Nothing is clipped.

    Args:
        pos: Positions of the controlled frame, shape (N, 3).
        quat: Orientations (x, y, z, w), shape (N, 4).
        cfg: The limits. :attr:`~WorkspaceLimitsCfg.max_pos_step` is not used.

    Returns:
        Tensors of shape (N,): the largest distance of a point beyond a face of the box [m] and the tilt above the
        limit [rad]. Both are zero inside the workspace.

    Raises:
        ValueError: If a pose is not finite or a quaternion is zero.
    """
    quat = _normalize(pos, quat)
    points = pos.unsqueeze(-2) + _rotate_points(quat, cfg.points)
    outside = torch.maximum(_const(cfg.pos_min, pos) - points, points - _const(cfg.pos_max, pos))
    pos_excess = outside.clamp_min(0.0).amax(dim=(-2, -1))
    if cfg.max_tilt is None:
        return pos_excess, torch.zeros_like(pos_excess)
    return pos_excess, _tilt_correction(quat, cfg.max_tilt)[1]


def _normalize(pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """Unit quaternion. Raises a ValueError for poses which are not finite or zero quaternions."""
    norm = quat.norm(dim=-1, keepdim=True)
    # combined, so that the GPU is waited for only once
    if not (torch.isfinite(pos).all() & torch.isfinite(quat).all() & (norm > 1e-6).all()):
        raise ValueError(f"Invalid end-effector pose: pos={pos}, quat={quat}")
    return quat / norm


@lru_cache
def _cached(values: tuple, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(values, device=device, dtype=dtype)


def _const(values: tuple, like: torch.Tensor) -> torch.Tensor:
    """Constant on the device of ``like``, copied there only once. Must not be modified."""
    # configs can hold lists (e.g. after loading from yaml), which are not hashable
    values = tuple(tuple(v) if isinstance(v, (list, tuple)) else v for v in values)
    return _cached(values, like.device, like.dtype)


def _rotate_points(quat: torch.Tensor, points: tuple[tuple[float, float, float], ...]) -> torch.Tensor:
    """The points (P, 3) rotated by each quaternion (N, 4), shape (N, P, 3)."""
    points = _const(points, quat).expand(quat.shape[0], -1, -1)
    vector, scalar = quat[:, None, :3].expand_as(points), quat[:, None, 3:]
    cross = 2.0 * torch.linalg.cross(vector, points)
    return points + scalar * cross + torch.linalg.cross(vector, cross)


def _tilt_correction(quat: torch.Tensor, max_tilt: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Axis (N, 3) in the parent frame and angle (N,) of the rotation which brings the tilt back to ``max_tilt``."""
    x, y, z, w = quat.unbind(dim=-1)
    # z axis of the frame (third column of the rotation matrix)
    z_axis = torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dim=-1)
    down = _const((0.0, 0.0, -1.0), quat).expand_as(z_axis)
    axis = torch.linalg.cross(z_axis, down)
    sin = axis.norm(dim=-1, keepdim=True)
    excess = (torch.atan2(sin.squeeze(-1), -z_axis[..., 2]) - max_tilt).clamp_min(0.0)
    # pointing straight up: every horizontal axis is a shortest rotation
    fallback = _const((1.0, 0.0, 0.0), quat).expand_as(axis)
    axis = torch.where(sin > 1e-6, axis / sin.clamp_min(1e-6), fallback)
    return axis, excess


def _quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions (x, y, z, w)."""
    v1, w1 = q1[..., :3], q1[..., 3:]
    v2, w2 = q2[..., :3], q2[..., 3:]
    vector = w1 * v2 + w2 * v1 + torch.linalg.cross(v1, v2)
    scalar = w1 * w2 - (v1 * v2).sum(dim=-1, keepdim=True)
    return torch.cat((vector, scalar), dim=-1)
