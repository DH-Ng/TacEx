"""Tests :mod:`tacex.workspace_limits` (pure torch, no simulation).

uv run python -m pytest source/tacex/test/test_workspace_limits.py -v
"""

import math

import pytest
import torch

from tacex.workspace_limits import WorkspaceLimitsCfg, clip_ee_target, limit_tilt, workspace_excess

CFG = WorkspaceLimitsCfg(pos_min=(0.3, -0.2, 0.05), pos_max=(0.7, 0.2, 0.4), max_tilt=math.radians(30.0))
DOWN = (1.0, 0.0, 0.0, 0.0)
"""180 deg about x: the z axis points down."""


def rot_x(angle: float) -> tuple[float, float, float, float]:
    """Rotation about x. ``pi`` points the z axis down, the tilt is ``abs(pi - angle)``."""
    return (math.sin(angle / 2), 0.0, 0.0, math.cos(angle / 2))


def tilt(quat: torch.Tensor) -> torch.Tensor:
    x, y = quat[..., 0], quat[..., 1]
    return torch.acos((2 * (x * x + y * y) - 1).clamp(-1.0, 1.0))


def test_target_inside_is_unchanged():
    pos, quat = torch.tensor([[0.5, 0.0, 0.2]]), torch.tensor([DOWN])
    new_pos, new_quat, violated = clip_ee_target(pos, quat, CFG)
    assert torch.allclose(new_pos, pos) and torch.allclose(new_quat, quat)
    assert not violated.any()


def test_position_is_clamped_to_box():
    pos = torch.tensor([[1.0, -1.0, 0.0], [0.5, 0.0, 0.2]])
    new_pos, _, violated = clip_ee_target(pos, torch.tensor([DOWN, DOWN]), CFG)
    assert torch.allclose(new_pos, torch.tensor([[0.7, -0.2, 0.05], [0.5, 0.0, 0.2]]))
    assert violated.tolist() == [True, False]


@pytest.mark.parametrize("angle", [math.pi - 1.0, math.pi + 1.0, 0.0])
def test_tilt_is_reduced_to_limit(angle):
    quat = torch.tensor([rot_x(angle)])
    _, new_quat, violated = clip_ee_target(torch.tensor([[0.5, 0.0, 0.2]]), quat, CFG)
    assert tilt(new_quat).item() == pytest.approx(CFG.max_tilt, abs=1e-3)
    assert violated.all()
    # a clipped target is not reported again
    assert not clip_ee_target(torch.tensor([[0.5, 0.0, 0.2]]), new_quat, CFG)[2].any()


def test_limit_tilt_keeps_yaw():
    # pointing down, then yawed by 90 deg
    half = math.sqrt(0.5)
    quat = torch.tensor([[half, half, 0.0, 0.0]])
    assert torch.allclose(limit_tilt(quat, 0.5), quat)


def test_step_is_limited():
    cfg = WorkspaceLimitsCfg(pos_min=CFG.pos_min, pos_max=CFG.pos_max, max_pos_step=0.05)
    current = torch.tensor([[0.5, 0.0, 0.2]])
    new_pos, _, violated = clip_ee_target(torch.tensor([[0.6, 0.0, 0.2]]), torch.tensor([DOWN]), cfg, current)
    assert torch.allclose(new_pos, torch.tensor([[0.55, 0.0, 0.2]]))
    assert not violated.any()


def test_invalid_input_raises():
    pos, quat = torch.tensor([[0.5, 0.0, 0.2]]), torch.tensor([DOWN])
    with pytest.raises(ValueError):
        clip_ee_target(pos * float("nan"), quat, CFG)
    with pytest.raises(ValueError):
        clip_ee_target(pos, quat * 0.0, CFG)
    with pytest.raises(ValueError):
        clip_ee_target(pos, quat, WorkspaceLimitsCfg(CFG.pos_min, CFG.pos_max, max_pos_step=0.1))
    with pytest.raises(ValueError):
        WorkspaceLimitsCfg(pos_min=(1.0, 0.0, 0.0), pos_max=(0.0, 1.0, 1.0))


# TCP and a point 5 cm to the side of it (+x of the controlled frame, also +x of the root frame if pointing down)
WIDE = WorkspaceLimitsCfg(CFG.pos_min, CFG.pos_max, points=((0.0, 0.0, 0.0), (0.05, 0.0, 0.0)))


def test_all_points_are_kept_inside():
    new_pos, _, violated = clip_ee_target(torch.tensor([[0.69, 0.0, 0.2]]), torch.tensor([DOWN]), WIDE)
    assert torch.allclose(new_pos, torch.tensor([[0.65, 0.0, 0.2]]))
    assert violated.all()
    assert not clip_ee_target(new_pos, torch.tensor([DOWN]), WIDE)[2].any()


def test_points_rotate_with_the_frame():
    cfg = WorkspaceLimitsCfg(CFG.pos_min, CFG.pos_max, points=((0.0, 0.0, 0.1),))
    pos = torch.tensor([[0.5, 0.0, 0.1], [0.5, 0.0, 0.1]])
    # pointing down the point is below the table limit, pointing up it is not
    new_pos, _, violated = clip_ee_target(pos, torch.tensor([DOWN, rot_x(0.0)]), cfg)
    assert torch.allclose(new_pos[:, 2], torch.tensor([0.15, 0.1]))
    assert violated.tolist() == [True, False]


def test_excess_of_measured_pose():
    pos = torch.tensor([[0.5, 0.0, 0.2], [0.68, 0.0, 0.2]])
    pos_excess, tilt_excess = workspace_excess(pos, torch.tensor([DOWN, DOWN]), WIDE)
    assert torch.allclose(pos_excess, torch.tensor([0.0, 0.03]), atol=1e-6)
    assert torch.allclose(tilt_excess, torch.zeros(2))
    _, tilt_excess = workspace_excess(pos[:1], torch.tensor([rot_x(math.pi - 1.0)]), CFG)
    assert tilt_excess.item() == pytest.approx(1.0 - CFG.max_tilt, abs=1e-4)


def test_points_which_do_not_fit_raise():
    cfg = WorkspaceLimitsCfg(CFG.pos_min, CFG.pos_max, points=((0.0, -0.3, 0.0), (0.0, 0.3, 0.0)))
    with pytest.raises(ValueError):
        clip_ee_target(torch.tensor([[0.5, 0.0, 0.2]]), torch.tensor([DOWN]), cfg)
    with pytest.raises(ValueError):
        WorkspaceLimitsCfg(CFG.pos_min, CFG.pos_max, points=())
