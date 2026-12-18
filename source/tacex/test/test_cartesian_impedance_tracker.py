"""Tests :class:`CartesianImpedanceTracker` on the Franka with GelSight Mini gripper (one env, free space).

Select the physics backend with ``TACEX_TEST_PHYSICS=physx`` (default) or ``newton``:

    uv run --extra isaacsim python -m pytest source/tacex/test/test_cartesian_impedance_tracker.py -v
"""

import contextlib

from isaaclab.app import launch_simulation

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, {"headless": True}))

"""Rest everything follows."""

import math
import os

import pytest
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

from tacex.controllers import CartesianImpedanceTracker, CartesianImpedanceTrackerCfg
from tacex.workspace_limits import WorkspaceLimitsCfg
from tacex_assets.robots.franka.franka_gsmini_gripper_rigid import FRANKA_PANDA_ARM_GSMINI_GRIPPER_RIGID_CFG

DT = 0.005
BACKEND = os.environ.get("TACEX_TEST_PHYSICS", "physx")


def physics_cfg():
    if BACKEND == "newton":
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        return NewtonCfg(solver_cfg=MJWarpSolverCfg(njmax=100, nconmax=20, integrator="implicitfast"))
    from isaaclab_physx.physics import PhysxCfg

    return PhysxCfg()


@pytest.fixture(scope="module")
def setup():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cuda:0", physics=physics_cfg()))
    cfg = FRANKA_PANDA_ARM_GSMINI_GRIPPER_RIGID_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    for name in ("panda_shoulder", "panda_forearm"):
        cfg.actuators[name] = cfg.actuators[name].replace(stiffness=0.0, damping=0.0, armature=0.1)
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2.0)
    scene_cfg.robot = cfg
    scene = InteractiveScene(scene_cfg)
    robot = scene["robot"]
    sim.reset()
    yield sim, robot


def run(sim, robot, tracker, steps):
    for _ in range(steps):
        tracker.apply(DT)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(DT)


def reset(sim, robot, tracker):
    joint_pos = robot.data.default_joint_pos.torch.clone()
    robot.write_joint_position_to_sim_index(position=joint_pos)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos))
    robot.set_joint_position_target_index(target=joint_pos)
    robot.reset()
    tracker.reset()
    sim.forward()
    robot.update(DT)


def errors(tracker, pos, quat):
    ee_pos, ee_quat = tracker.ee_pose_b
    return (ee_pos - pos).norm().item(), math_utils.quat_error_magnitude(ee_quat, quat).item()


def test_holds_pose(setup):
    sim, robot = setup
    tracker = CartesianImpedanceTracker(robot, CartesianImpedanceTrackerCfg())
    reset(sim, robot, tracker)
    pos, quat = (x.clone() for x in tracker.ee_pose_b)
    run(sim, robot, tracker, 400)
    pos_error, rot_error = errors(tracker, pos, quat)
    print(f"[{BACKEND}] hold: {pos_error * 1000:.2f} mm, {math.degrees(rot_error):.2f} deg")
    assert pos_error < 0.005 and rot_error < math.radians(2.0)


@pytest.mark.parametrize("stiffness_scale", [1.0, 0.5])
def test_tracks_pose_step(setup, stiffness_scale):
    sim, robot = setup
    tracker = CartesianImpedanceTracker(robot, CartesianImpedanceTrackerCfg())
    reset(sim, robot, tracker)
    pos, quat = (x.clone() for x in tracker.ee_pose_b)
    pos += torch.tensor([[0.05, -0.04, 0.06]], device=robot.device)
    yaw = math_utils.quat_from_angle_axis(
        torch.tensor([0.2], device=robot.device), torch.tensor([[0.0, 0.0, 1.0]], device=robot.device)
    )
    quat = math_utils.quat_mul(yaw, quat)
    stiffness = torch.tensor([500.0] * 3 + [50.0] * 3, device=robot.device) * stiffness_scale
    tracker.set_gains(stiffness)
    tracker.set_target(pos, quat)
    run(sim, robot, tracker, 999)
    last = tuple(x.clone() for x in tracker.ee_pose_b)
    run(sim, robot, tracker, 1)
    pos_error, rot_error = errors(tracker, pos, quat)
    # end-effector speed, not joint speed: the redundant DoF is undamped by default, as in franky
    speed = (errors(tracker, *last)[0]) / DT
    print(
        f"[{BACKEND}] step x{stiffness_scale}: {pos_error * 1000:.2f} mm, {math.degrees(rot_error):.2f} deg, {speed * 1000:.3f} mm/s"
    )
    assert pos_error < 0.01 and rot_error < math.radians(3.0)
    assert speed < 0.005


def test_stiffness_is_limited_per_axis(setup):
    _, robot = setup
    tracker = CartesianImpedanceTracker(robot, CartesianImpedanceTrackerCfg())
    tracker.set_gains(torch.tensor([[1.0, 500.0, 1e5, 0.01, 50.0, 1e4]], device=robot.device))
    low_t, high_t = tracker.cfg.translational_stiffness_limits
    low_r, high_r = tracker.cfg.rotational_stiffness_limits
    expected = [low_t, 500.0, high_t, low_r, 50.0, high_r]
    assert torch.allclose(tracker._stiffness_target, torch.tensor([expected], device=robot.device))


def test_tracks_pose_step_anisotropic(setup):
    sim, robot = setup
    tracker = CartesianImpedanceTracker(robot, CartesianImpedanceTrackerCfg())
    reset(sim, robot, tracker)
    pos, quat = (x.clone() for x in tracker.ee_pose_b)
    pos += torch.tensor([[0.03, -0.03, 0.03]], device=robot.device)
    tracker.set_gains(torch.tensor([200.0, 200.0, 1500.0, 20.0, 20.0, 150.0], device=robot.device))
    tracker.set_target(pos, quat)
    run(sim, robot, tracker, 1500)
    pos_error, rot_error = errors(tracker, pos, quat)
    print(f"[{BACKEND}] anisotropic: {pos_error * 1000:.2f} mm, {math.degrees(rot_error):.2f} deg")
    assert pos_error < 0.01 and rot_error < math.radians(3.0)


def test_rejects_pd_actuators(setup):
    _, robot = setup
    cfg = CartesianImpedanceTrackerCfg(joint_names=["panda_finger_joint.*"])
    with pytest.raises(ValueError):
        CartesianImpedanceTracker(robot, cfg).apply(DT)


def test_target_is_limited_to_workspace(setup):
    sim, robot = setup
    start = CartesianImpedanceTracker(robot, CartesianImpedanceTrackerCfg())
    reset(sim, robot, start)
    pos, quat = (x.clone() for x in start.ee_pose_b)
    # box which ends 3 cm above the start pose
    limits = WorkspaceLimitsCfg(pos_min=tuple((pos[0] - 0.1).tolist()), pos_max=tuple((pos[0] + 0.03).tolist()))
    tracker = CartesianImpedanceTracker(robot, CartesianImpedanceTrackerCfg(workspace_limits=limits))
    tracker.set_target(pos + torch.tensor([[0.0, 0.0, 0.2]], device=robot.device), quat)
    assert tracker.workspace_violation.all()
    run(sim, robot, tracker, 1000)
    height = (tracker.ee_pose_b[0] - pos)[0, 2].item()
    print(f"[{BACKEND}] limited: rose {height * 1000:.2f} mm of 30 mm allowed")
    assert 0.02 < height < 0.04
    tracker.reset()
    assert not tracker.workspace_violation.any()
