"""Scripted motions of :mod:`tacex_tasks.assembly.utils.screw_motion` with an ideal gripper, without simulation."""

import math

import torch

import isaaclab.utils.math as math_utils

from tacex_tasks.assembly.utils.screw_motion import (
    DONE,
    PullMotion,
    ScrewMotion,
    SweepMotion,
    holds_after_pull,
    is_threaded,
    stays_held,
)

WRIST_LIMITS = (-2.897, 2.897)


def run(motion, num_envs: int, wrist_start: float = 0.0):
    """Follow the actions exactly. Returns the angle turned with closed and with open gripper [rad], and the wrist."""
    pos = motion.start_pos.clone()
    yaw, wrist = torch.zeros(num_envs), torch.full((num_envs,), wrist_start)
    closed, opened = torch.zeros(num_envs), torch.zeros(num_envs)
    zeros = torch.zeros(num_envs)
    for _ in range(20000):
        quat = math_utils.quat_mul(
            math_utils.quat_from_euler_xyz(zeros, zeros, yaw),
            torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(num_envs, 4),
        )
        action, gripper_open = motion.step(pos, quat, wrist)
        if motion.done.all():
            return closed, opened, wrist
        pos = pos + action[:, :3] * motion.position_scale
        delta = action[:, 5] * motion.rotation_scale
        yaw, wrist = yaw + delta, wrist - delta
        assert (wrist > WRIST_LIMITS[0]).all() and (wrist < WRIST_LIMITS[1]).all()
        closed += torch.where(gripper_open, 0.0, delta)
        opened += torch.where(gripper_open, delta, 0.0)
    raise AssertionError(f"not done, phases {motion.phase.tolist()}")


def start_pose(num_envs: int):
    return torch.zeros(num_envs, 3), torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(num_envs, 1)


def test_screw_regrasps():
    motion = ScrewMotion(*start_pose(4), WRIST_LIMITS, 0.04, 0.02, 0.097, turns=2.0)
    closed, opened, _ = run(motion, 4)
    assert torch.allclose(motion.turned, torch.tensor(4.0 * math.pi), atol=math.radians(10.0))
    assert torch.allclose(-closed, motion.turned, atol=math.radians(10.0))
    assert (motion.regrasps > 0).all() and (motion.phase == DONE).all()
    # turned back by whole sectors of the hexagon
    sectors = opened / (math.pi / 3.0)
    assert torch.allclose(sectors, sectors.round(), atol=0.1)


def test_screw_without_regrasp():
    motion = ScrewMotion(*start_pose(1), WRIST_LIMITS, 0.04, 0.02, 0.097, turns=0.5)
    run(motion, 1, wrist_start=-2.0)
    assert motion.regrasps.item() == 0


def test_sweep():
    motion = SweepMotion(*start_pose(2), 0.04, 0.02, 0.097, angle=math.radians(60.0))
    closed, _, wrist = run(motion, 2)
    assert motion.done.all()
    assert torch.allclose(closed, torch.zeros(2), atol=math.radians(10.0))
    assert torch.allclose(wrist, torch.zeros(2), atol=math.radians(10.0))


def test_pull():
    motion = PullMotion(*start_pose(2), 0.04, 0.02, 0.097)
    closed, opened, _ = run(motion, 2)
    assert motion.done.all()
    assert (motion.rise > 0.007).all()  # nothing holds the ideal gripper
    assert torch.allclose(closed + opened, torch.zeros(2), atol=1e-4)
    assert stays_held(motion.rise, torch.zeros(2)).tolist() == [False, False]


def test_is_threaded():
    turned = torch.full((4,), 2.0 * math.pi)
    down = torch.tensor([0.0019, 0.0001, 0.02, 0.0019])
    rise = torch.tensor([0.0002, 0.0002, 0.0002, 0.008])
    assert is_threaded(turned, down, rise).tolist() == [True, False, False, False]


def test_holds_after_pull():
    turned = torch.full((4,), 2.0 * math.pi)
    rise = torch.tensor([0.0002, 0.008, 0.0002, 0.0002])
    width_change = torch.tensor([0.0001, 0.0001, -0.008, 0.0035])
    assert holds_after_pull(turned, rise, width_change).tolist() == [True, False, False, True]
