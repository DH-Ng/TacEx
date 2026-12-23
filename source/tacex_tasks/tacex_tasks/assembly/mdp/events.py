# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Reset and startup terms of the grasped assembly tasks."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset


def reset_fixed_on_plate(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    x: tuple[float, float],
    y: tuple[float, float],
    height: float,
    lift: float,
    yaw: tuple[float, float] = (-math.pi, math.pi),
    seated_assets: tuple[str, ...] = (),
) -> None:
    """Place the plate flat at a random ``yaw`` and ``x``, ``y`` in the robot root frame, the fixed asset on its centre.

    ``height`` is the one of the top face of the plate, the origin of the fixed asset is ``lift`` above it. The
    ``seated_assets`` get the pose of the fixed asset.
    """
    root = env.scene["robot"].data.default_root_state.torch[env_ids, :3] + env.scene.env_origins[env_ids]
    ranges = torch.tensor([x, y, yaw], device=env.device)
    sample = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(root), 3), device=env.device)

    pos = root.clone()
    pos[:, :2] += sample[:, :2]
    pos[:, 2] += height
    zeros = torch.zeros_like(sample[:, 2])
    quat = math_utils.quat_from_euler_xyz(zeros, zeros, sample[:, 2])

    # the plate keeps the scene name of the NIST board, the reset bank stores its state by that name
    for name, above in (("nistboard", 0.0), ("fixed_asset", lift), *((name, lift) for name in seated_assets)):
        asset = env.scene[name]
        asset_pos = pos + torch.tensor((0.0, 0.0, above), device=env.device)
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


def set_gelpad_compliance(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Make the gelpads compliant in Newton (MuJoCo-Warp), which ignores the compliant contact of the PhysX material.

    The gelpad shapes get a raw MuJoCo contact time constant (``gelpad_timeconst`` of the task), the friction
    ``gelpad_friction`` and a contact priority above the other shapes, so that their softness is used for contacts with
    them. Written on the Newton model and then synced to the solver. Does nothing with PhysX. A reset term which writes
    once, since the Newton model does not exist yet at startup.
    """
    try:
        from isaaclab_newton.physics import NewtonManager
    except ImportError:
        return
    solver = getattr(NewtonManager, "_solver", None)
    if solver is None or not hasattr(solver, "mjw_model"):
        return
    if getattr(env, "_gelpad_model_id", None) == id(solver.mjw_model):
        return
    env._gelpad_model_id = id(solver.mjw_model)

    import numpy as np
    import warp as wp
    from newton import ModelFlags

    model = NewtonManager.get_model()
    pads = [i for i, label in enumerate(model.shape_label) if "gelpad" in label]
    if not pads:
        raise RuntimeError("No gelpad shapes in the Newton model.")
    task = env.cfg.task

    def write(array: wp.array, value) -> None:
        values = array.numpy().copy()
        values[pads] = value
        array.assign(wp.array(values, dtype=array.dtype, device=array.device))

    write(model.mujoco.solref, (task.gelpad_timeconst, 1.0))
    write(model.mujoco.solref_mode, 1)  # raw MuJoCo solref
    write(model.mujoco.geom_priority, 1)
    write(model.shape_material_mu, task.gelpad_friction)
    # the priority is only read when the solver is built
    mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
    priority = solver.mjw_model.geom_priority
    values = priority.numpy().copy()
    values[np.isin(mapping, pads)] = 1
    priority.assign(wp.array(values, dtype=priority.dtype, device=priority.device))
    NewtonManager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


class randomize_joint_friction(ManagerTermBase):
    """Scale the friction of every joint in ``asset_cfg`` by its own random factor, around the values of the asset."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        # read before the first write
        self.nominal = self.asset.data.joint_friction_coeff.torch.clone()

    def __call__(
        self, env: ManagerBasedRLEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg, scale_range: tuple[float, float]
    ):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        nominal = self.nominal[env_ids][:, asset_cfg.joint_ids]
        friction = nominal * math_utils.sample_uniform(*scale_range, nominal.shape, device=env.device)
        kwargs = {}
        if "physx" in type(self.asset).__module__:
            kwargs["joint_dynamic_friction_coeff"] = friction
        self.asset.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=friction, joint_ids=asset_cfg.joint_ids, env_ids=env_ids, **kwargs
        )


class change_held_tilt(ManagerTermBase):
    """Now and then give the held part a new tilt between the fingers, as if it was pushed, during the episode.

    Runs every step and keeps its own timers, so that ``env.cfg.task.tilt_change_interval_s`` can be set on the command
    line. None: does nothing. The new tilt is drawn from the ``tilt_range`` of the reset. The part turns about the
    finger axis around the gelpad centre, and only while it is above the hole.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.time_left = torch.full((env.num_envs,), torch.inf, device=env.device)
        self.pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        """Envs which need a new timer."""

    def reset(self, env_ids=None):
        self.pending[slice(None) if env_ids is None else env_ids] = True

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        ee_cfg: SceneEntityCfg,
        held_asset_cfg: SceneEntityCfg,
    ):
        interval = env.cfg.task.tilt_change_interval_s
        if interval is None:
            return
        reset_term = env.cfg.events.reset_strategies.params["reset_term"]
        params = reset_term.params["terms"]["reset_held_asset"].params
        low, high = params["tilt_range"]
        if high <= low:
            raise ValueError("Tilt changes need a tilt range at reset, e.g. env.tactile.grasp_ranges=[3,3,10].")

        sample = math_utils.sample_uniform
        self.time_left[self.pending] = sample(*interval, (int(self.pending.sum()),), device=env.device)
        self.pending[:] = False
        self.time_left -= env.step_dt
        due = self.time_left <= 0.0
        self.time_left[due] = sample(*interval, (int(due.sum()),), device=env.device)
        # a part in the hole cannot turn freely
        context = env.termination_manager.get_term_cfg("progress_context").func
        ids = (due & (context.z_distance > env.cfg.task.depth + 0.005)).nonzero().flatten()
        if len(ids) == 0:
            return

        robot, held = env.scene[ee_cfg.name], env.scene[held_asset_cfg.name]
        ee_pos = robot.data.body_link_pos_w.torch[ids, ee_cfg.body_ids].view(-1, 3)
        ee_quat = robot.data.body_link_quat_w.torch[ids, ee_cfg.body_ids].view(-1, 4)
        pos, quat = held.data.root_link_pos_w.torch[ids], held.data.root_link_quat_w.torch[ids]
        # current tilt: rotation about the y axis of the end effector relative to the straight grasp
        straight = math_utils.quat_mul(
            ee_quat, params["gripper_grasp_quat"].quat_t(env.device).expand(len(ids), -1)
        )
        straight = math_utils.quat_mul(straight, math_utils.quat_inv(params["held_asset_grasp_point"].quat_t(env.device).expand(len(ids), -1)))
        difference = math_utils.quat_mul(math_utils.quat_inv(ee_quat), math_utils.quat_mul(quat, math_utils.quat_inv(straight)))
        difference = math_utils.quat_mul(difference, ee_quat)
        tilt = 2.0 * torch.atan2(difference[:, 1], difference[:, 3])
        tilt = torch.atan2(torch.sin(tilt), torch.cos(tilt))
        change = sample(low, high, (len(ids),), device=env.device) - tilt
        zeros = torch.zeros_like(change)
        rotation = math_utils.quat_mul(
            math_utils.quat_mul(ee_quat, math_utils.quat_from_euler_xyz(zeros, change, zeros)),
            math_utils.quat_inv(ee_quat),
        )
        new_pos = ee_pos + math_utils.quat_apply(rotation, pos - ee_pos)
        new_quat = math_utils.quat_mul(rotation, quat)
        held.write_root_link_pose_to_sim_index(root_pose=torch.cat((new_pos, new_quat), dim=1), env_ids=ids)
