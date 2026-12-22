"""Scripted turning of a grasped part, after a policy has put it in place.

The motions only use what a real robot measures: the pose of the TCP, the wrist angle (joint 7) and the gripper they
command themselves. So the same code drives many simulated envs (batched) or one real robot.

Every step, a motion returns the normalized pose actions of the Cartesian impedance action (position delta and rotation
vector in the root frame) and whether the gripper shall be open::

    motion = ScrewMotion(tcp_pos, tcp_quat, wrist_limits, step_dt, position_scale, rotation_scale)
    while not motion.done.all():
        action, gripper_open = motion.step(tcp_pos, tcp_quat, wrist_pos)

Positions are in the robot root frame, quaternions are (x, y, z, w). Clockwise (seen from above) turns the nut in and
increases the wrist angle.
"""

from __future__ import annotations

import math

import torch

import isaaclab.utils.math as math_utils

M16_PITCH = 0.002
"""Thread pitch of the M16 bolt [m]."""

TURN, OPEN, BACK, LEVEL, CLOSE, PULL, DONE, LOWER = range(8)

PHASE_NAMES = {
    TURN: "turning",
    OPEN: "opening the gripper",
    BACK: "turning back",
    LEVEL: "levelling",
    CLOSE: "closing the gripper",
    PULL: "pulling up",
    DONE: "done",
    LOWER: "lowering",
}


def yaw_of(quat: torch.Tensor) -> torch.Tensor:
    return math_utils.euler_xyz_from_quat(quat)[2]


def wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def is_threaded(turned: torch.Tensor, down: torch.Tensor, rise: torch.Tensor, pitch: float = M16_PITCH) -> torch.Tensor:
    """Whether a part is on the thread: it went down about with the pitch and stayed there when pulled.

    Args:
        turned: Angle the part was screwed in [rad].
        down: Way it went down meanwhile [m]. Much more than the pitch gives means it fell or slid instead.
        rise: Way it came up when pulled [m].
    """
    expected = turned / (2.0 * math.pi) * pitch
    follows = (down > 0.5 * expected) & (down < 1.5 * expected + 0.0005)
    return (turned > math.pi / 2) & follows & (rise < 0.002)


def holds_after_pull(turned: torch.Tensor, rise: torch.Tensor, width_change: torch.Tensor) -> torch.Tensor:
    """The check of :func:`is_threaded` for a real robot, which cannot see the part.

    The depth of the TCP tells nothing, the fingers slide along the part and grip it at other heights after a regrasp.
    What it does measure: after screwing, the gripper still holds the part and the pull does not lift it. The gripper
    holds the M16 nut at its width on two flats, or up to 3.7 mm wider if a regrasp landed on two corners.

    Args:
        turned: Angle the gripper screwed [rad].
        rise: Way the TCP came up when pulled [m].
        width_change: Gripper width after the pull minus the one on the part at the start [m].
    """
    return (turned > math.pi / 2) & stays_held(rise, width_change)


def stays_held(rise: torch.Tensor, width_change: torch.Tensor) -> torch.Tensor:
    """Whether a pull did not lift the part and the gripper still holds it, as measured by a real robot.

    Args:
        rise: Way the TCP came up when pulled [m].
        width_change: Gripper width after the pull minus the one on the part before [m].
    """
    return (rise < 0.002) & (width_change > -0.001) & (width_change < 0.0045)


class _Motion:
    """Common part of the motions: holding the pose and turning about the vertical axis."""

    def __init__(self, pos, quat, step_dt: float, position_scale: float, rotation_scale: float):
        self.step_dt = step_dt
        self.position_scale = position_scale
        self.rotation_scale = rotation_scale
        num_envs, device = pos.shape[0], pos.device
        self.start_pos = pos.clone()
        self.hold_pos = pos.clone()
        self.phase = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._yaw = yaw_of(quat)
        self._steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._remaining = torch.zeros(num_envs, device=device)
        self._mark = torch.zeros(num_envs, device=device)

    def _enter(self, mask: torch.Tensor, phase: int, pos: torch.Tensor | None = None) -> None:
        self.phase[mask] = phase
        self._steps[mask] = 0
        self._mark[mask] = self._remaining[mask]
        if pos is not None:
            self.hold_pos[mask] = pos[mask]

    def _track_yaw(self, quat: torch.Tensor) -> torch.Tensor:
        """Count the step and return the yaw change since the last one."""
        yaw = yaw_of(quat)
        delta, self._yaw = wrap(yaw - self._yaw), yaw
        self._steps += 1
        return delta

    def _stuck(self) -> torch.Tensor:
        """Less than 10 deg of progress in the last 100 steps of the phase."""
        check = self._steps % 100 == 0
        stuck = check & ((self._remaining - self._mark).abs() < math.radians(10.0))
        self._mark = torch.where(check, self._remaining, self._mark)
        return stuck

    def _yaw_command(self, speed: float) -> torch.Tensor:
        return (2.0 * self._remaining / self.rotation_scale).clamp(-speed, speed)

    def _action(self, pos, quat, target_pos, yaw_command) -> torch.Tensor:
        action = torch.zeros(pos.shape[0], 6, device=pos.device)
        action[:, :3] = ((target_pos - pos) / self.position_scale).clamp(-0.5, 0.5)
        # keep the gripper pointing down
        axis = pos.new_tensor([0.0, 0.0, 1.0]).expand_as(pos)
        tilt = torch.cross(math_utils.quat_apply(quat, axis), -axis, dim=-1)
        action[:, 3:5] = (tilt[:, :2] / self.rotation_scale).clamp(-1.0, 1.0)
        action[:, 5] = yaw_command
        return action

    def _seconds(self, duration: float) -> torch.Tensor:
        return self._steps >= round(duration / self.step_dt)

    @property
    def done(self) -> torch.Tensor:
        return self.phase == DONE


class PullMotion(_Motion):
    """Pull upwards with the closed gripper without turning, then lower back. Tests whether a part is on the thread."""

    def __init__(self, pos, quat, step_dt: float, position_scale: float, rotation_scale: float, pull: float = 0.008):
        super().__init__(pos, quat, step_dt, position_scale, rotation_scale)
        self.pull = pull
        self.phase[:] = PULL
        self.rise = torch.zeros_like(self._remaining)
        """Way the TCP came up when pulling [m]."""

    def step(self, pos, quat, wrist=None) -> tuple[torch.Tensor, torch.Tensor]:
        self._track_yaw(quat)
        pulled = (self.phase == PULL) & self._seconds(2.0)
        lowered = (self.phase == LOWER) & self._seconds(1.5)
        self.rise = torch.where(pulled, pos[:, 2] - self.start_pos[:, 2], self.rise)
        self._enter(pulled, LOWER)
        self._enter(lowered, DONE)
        target = self.start_pos.clone()
        target[:, 2] += self.pull * (self.phase == PULL)
        yaw = torch.zeros_like(self._remaining)
        return self._action(pos, quat, target, yaw), torch.zeros_like(pulled)


class ScrewMotion(_Motion):
    """Screw a nut in, regrasping at the wrist limit, then pull upwards.

    The fingers have to hold two flats of a hexagon nut: for a regrasp the gripper opens, turns back by a multiple of
    60 deg and closes again. The sideways position stays where the motion started.
    """

    def __init__(
        self,
        pos: torch.Tensor,
        quat: torch.Tensor,
        wrist_limits: tuple[float, float],
        step_dt: float,
        position_scale: float,
        rotation_scale: float,
        turns: float = 1.0,
        speed: float = 0.5,
        push: float = 0.001,
        pull: float = 0.008,
        max_regrasps: int = 10,
    ):
        super().__init__(pos, quat, step_dt, position_scale, rotation_scale)
        self.wrist_limits = wrist_limits
        self.height = pos[:, 2].clone()
        """Height of the TCP which the motion holds [m]."""
        self.speed, self.push, self.pull, self.max_regrasps = speed, push, pull, max_regrasps
        # negative is clockwise
        self._remaining[:] = self._mark[:] = -turns * 2.0 * math.pi
        self.turned = torch.zeros_like(self._remaining)
        """Angle turned with a closed gripper, clockwise [rad]."""
        self.regrasps = torch.zeros_like(self.phase)
        self.pull_start_z = pos[:, 2].clone()
        self.rise = torch.zeros_like(self._remaining)
        """Way the TCP came up when pulling [m]."""
        self._back = torch.zeros_like(self._remaining)

    def step(self, pos, quat, wrist) -> tuple[torch.Tensor, torch.Tensor]:
        delta = self._track_yaw(quat)
        phase = self.phase.clone()
        # the height only follows downwards, else the gripper creeps up and off the nut
        self.height = torch.where(phase == TURN, torch.minimum(self.height, pos[:, 2]), self.height)

        # progress
        turning = phase == TURN
        self.turned = torch.where(turning, self.turned - delta, self.turned)
        self._remaining = torch.where(turning, self._remaining - delta, self._remaining)
        backing = phase == BACK
        self._back = torch.where(backing, self._back - delta, self._back)
        stuck = torch.where(turning, self._stuck(), torch.zeros_like(turning))
        stuck_back = backing & (self._steps >= round(8.0 / self.step_dt))

        # transitions
        finished = turning & (self._remaining > -math.radians(5.0))
        blocked = turning & ~finished & (stuck | (self.wrist_limits[1] - wrist < 0.15))
        sector = math.pi / 3.0
        room = torch.floor((wrist - self.wrist_limits[0] - 0.3) / sector)
        regrasp = blocked & (room >= 1) & (self.regrasps < self.max_regrasps)
        pulling = finished | (blocked & ~regrasp)
        opened = (phase == OPEN) & self._seconds(0.6)
        turned_back = backing & ((self._back.abs() < math.radians(2.0)) | stuck_back)
        levelled = (phase == LEVEL) & self._seconds(0.4)
        closed = (phase == CLOSE) & self._seconds(0.6)
        pulled = (phase == PULL) & self._seconds(2.0)

        self._back = torch.where(regrasp, room * sector, self._back)
        self.regrasps += regrasp.long()
        self.pull_start_z = torch.where(pulling, pos[:, 2], self.pull_start_z)
        self.rise = torch.where(pulled, pos[:, 2] - self.pull_start_z, self.rise)
        self._enter(regrasp, OPEN, pos)
        self._enter(pulling, PULL, pos)
        self._enter(opened, BACK)
        self._enter(turned_back, LEVEL)
        self._enter(levelled, CLOSE)
        self._enter(closed, TURN)
        self._enter(pulled, DONE, pos)

        # commands
        target = self.hold_pos.clone()
        target[:, :2] = self.start_pos[:, :2]
        screwing = self.phase < PULL
        target[:, 2] = torch.where(screwing, self.height, target[:, 2])
        target[:, 2] -= self.push * (self.phase == TURN)
        target[:, 2] += self.pull * (self.phase == PULL)
        yaw = torch.zeros_like(self._remaining)
        yaw = torch.where(self.phase == TURN, self._yaw_command(self.speed), yaw)
        back = (2.0 * self._back / self.rotation_scale).clamp(-1.0, 1.0)
        yaw = torch.where(self.phase == BACK, back, yaw)
        gripper_open = (self.phase == OPEN) | (self.phase == BACK) | (self.phase == LEVEL)
        return self._action(pos, quat, target, yaw), gripper_open


class SweepMotion(_Motion):
    """Turn a held part to one side, to the other one and back, without moving it. For the gear."""

    def __init__(
        self,
        pos: torch.Tensor,
        quat: torch.Tensor,
        step_dt: float,
        position_scale: float,
        rotation_scale: float,
        angle: float = math.radians(60.0),
        speed: float = 0.3,
    ):
        super().__init__(pos, quat, step_dt, position_scale, rotation_scale)
        self.speed = speed
        self._sweeps = (angle, -2.0 * angle, angle)
        self._sweep = torch.zeros_like(self.phase)
        self._remaining[:] = self._mark[:] = angle

    def step(self, pos, quat, wrist=None) -> tuple[torch.Tensor, torch.Tensor]:
        delta = self._track_yaw(quat)
        turning = self.phase == TURN
        self._remaining = torch.where(turning, self._remaining - delta, self._remaining)
        reached = turning & ((self._remaining.abs() < math.radians(2.0)) | self._stuck())
        self._sweep += reached.long()
        over = reached & (self._sweep >= len(self._sweeps))
        following = self._sweep.clamp_max(len(self._sweeps) - 1)
        self._remaining = torch.where(reached, self._remaining.new_tensor(self._sweeps)[following], self._remaining)
        self._enter(reached & ~over, TURN)
        self._enter(over, DONE)
        yaw = torch.where(self.phase == TURN, self._yaw_command(self.speed), torch.zeros_like(self._remaining))
        return self._action(pos, quat, self.hold_pos, yaw), torch.zeros_like(turning)
