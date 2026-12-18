"""Wrapper around an Isaac Lab Articulation that extends it for TacEx.

- Adds IK movement of the robot (omits need of external DiffIK logic in environments).
- Adds robot reset with natural movement to reset pose, instead of "teleporting".
    - useful for Factory env's, UIPC env's or Real Env's
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import warp as wp

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.controllers.differential_ik import DifferentialIKController

from ..utils.newton_gelpad_checkbox import add_newton_gelpad_checkbox
from ..utils.newton_workspace_vis import NewtonWorkspaceVis
from ..workspace_limits import clip_ee_target, workspace_excess

if TYPE_CHECKING:
    from .tacex_robot_cfg import TacExRobotCfg


class TacExRobot:
    """Articulation with built-in differential IK.

    Holds an Isaac Lab :class:`Articulation` (:attr:`articulation`) instead of subclassing it. Reading and assigning
    attributes which are not defined here is forwarded to it, so the robot can be used like an articulation, e.g. registered in
    ``scene.articulations``. Register the robot itself, not :attr:`articulation`: otherwise IK is not applied.

    Note: ``isinstance(robot, Articulation)`` is False. Pass :attr:`articulation` to code which checks the type.

    Cartesian targets (in the robot root frame) are set with :meth:`set_ee_pose_target`. Envs with a Cartesian
    target get their joint targets computed by IK inside :meth:`write_data_to_sim`, i.e., on every physics step.
    """

    cfg: TacExRobotCfg

    def __init__(self, cfg: TacExRobotCfg) -> None:
        self.articulation = Articulation(cfg)
        self._ik_controller = None
        self._gelpad_checkbox_pending = cfg.newton_gelpad_checkbox is not None
        self._workspace_vis = None
        if cfg.workspace_limits is not None and cfg.newton_workspace_checkbox is not None:
            self._workspace_vis = NewtonWorkspaceVis(cfg.newton_workspace_checkbox)
        self._workspace_vis_pending = self._workspace_vis is not None

    def __getattr__(self, name: str):
        # only called if the attribute is not found on the wrapper
        if name == "articulation":
            raise AttributeError(name)
        return getattr(self.articulation, name)

    def __setattr__(self, name: str, value):
        # Attributes which only the articulation has are set on it, all others on the wrapper.
        # The class is checked instead of the instance, to not evaluate properties (they can fail before `sim.reset()`).
        articulation = self.__dict__.get("articulation")
        own = name in self.__dict__ or hasattr(type(self), name)
        if (
            not own
            and articulation is not None
            and (name in articulation.__dict__ or hasattr(type(articulation), name))
        ):
            setattr(articulation, name, value)
        else:
            super().__setattr__(name, value)

    # MARK: initialization

    def _init_ik_controller(self):
        """Creates the IK buffers on first use, since they need the initialized articulation (after ``sim.reset()``)."""
        if self._ik_controller is not None:
            return
        cfg = self.cfg
        self._ik_controller = DifferentialIKController(
            cfg=cfg.ik_controller_cfg, num_envs=self.num_instances, device=self.device
        )

        body_ids, _ = self.find_bodies(cfg.ik_body_name)
        self._ik_body_idx = body_ids[0]
        self._ik_joint_ids, _ = self.find_joints(cfg.ik_joint_names)
        self._ik_joint_set = set(self._ik_joint_ids)

        # For a fixed base robot, the jacobian has no row for the root body and no columns for the 6 base DoFs.
        if self.is_fixed_base:
            self._jacobi_body_idx = self._ik_body_idx - 1
            self._jacobi_joint_ids = list(self._ik_joint_ids)
        else:
            self._jacobi_body_idx = self._ik_body_idx
            self._jacobi_joint_ids = [i + 6 for i in self._ik_joint_ids]

        self._ee_pos_offset = torch.tensor(cfg.ee_offset_pos, device=self.device).repeat(self.num_instances, 1)
        self._ee_rot_offset = torch.tensor(cfg.ee_offset_rot, device=self.device).repeat(self.num_instances, 1)

        self._ik_commands = torch.zeros((self.num_instances, self._ik_controller.action_dim), device=self.device)
        if self._ik_controller.action_dim == 7:
            self._ik_commands[:, 6] = 1.0  # valid default quaternion (x, y, z, w)
        self._cartesian_mask = torch.zeros(self.num_instances, dtype=torch.bool, device=self.device)
        """False: env uses joint targets, True: env uses cartesian target (IK)."""
        self.workspace_violation = torch.zeros(self.num_instances, dtype=torch.bool, device=self.device)
        """True: the last cartesian target of the env was outside :attr:`TacExRobotCfg.workspace_limits`."""

    # MARK: public API

    @property
    def ik_joint_ids(self) -> list[int]:
        """Ids of the joints that are controlled by IK."""
        self._init_ik_controller()
        return self._ik_joint_ids

    def _body_pose_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Pose of the IK body (without offset) in the robot root frame."""
        self._init_ik_controller()
        body_pose_w = self.data.body_pose_w.torch[:, self._ik_body_idx]
        root_pose_w = self.data.root_pose_w.torch
        return math_utils.subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], body_pose_w[:, 0:3], body_pose_w[:, 3:7]
        )

    @property
    def ee_pose_b(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Pose (pos, quat) of the controlled frame (incl. offset) in the robot root frame."""
        body_pos_b, body_quat_b = self._body_pose_b()
        return math_utils.combine_frame_transforms(body_pos_b, body_quat_b, self._ee_pos_offset, self._ee_rot_offset)

    @property
    def workspace_excess(self) -> tuple[torch.Tensor, torch.Tensor]:
        """How far the measured pose is outside :attr:`TacExRobotCfg.workspace_limits`: position [m] and tilt [rad],
        see :func:`~tacex.workspace_limits.workspace_excess`. Zeros without limits."""
        if self.cfg.workspace_limits is None:
            zeros = torch.zeros(self.num_instances, device=self.device)
            return zeros, zeros.clone()
        return workspace_excess(*self.ee_pose_b, self.cfg.workspace_limits)

    def set_ee_pose_target(
        self, pos: torch.Tensor, quat: torch.Tensor, env_ids: Sequence[int] | torch.Tensor | None = None
    ) -> None:
        """Set a cartesian target pose (root frame) and switch the corresponding envs to cartesian control.

        With :attr:`TacExRobotCfg.workspace_limits`, the target is clipped to the workspace first and
        :attr:`workspace_violation` tells which envs requested a target outside of it.

        Args:
            pos: Target positions, shape (len(env_ids), 3).
            quat: Target orientations (x, y, z, w), shape (len(env_ids), 4).
            env_ids: Envs to apply the target to. Defaults to all.
        """
        self._init_ik_controller()
        if env_ids is None:
            env_ids = slice(None)
        limits = self.cfg.workspace_limits
        if limits is not None:
            current_pos = None if limits.max_pos_step is None else self.ee_pose_b[0][env_ids]
            pos, quat, violated = clip_ee_target(pos, quat, limits, current_pos)
            self.workspace_violation[env_ids] = violated
        self._ik_commands[env_ids, :3] = pos
        self._ik_commands[env_ids, 3:] = quat
        self._ik_controller.set_command(self._ik_commands)
        self._cartesian_mask[env_ids] = True

    def set_joint_position_target_index(
        self,
        *,
        target: torch.Tensor,
        joint_ids: Sequence[int] | slice | None = None,
        env_ids: Sequence[int] | None = None,
    ):
        """Set joint position targets into internal buffers.

        Same as the Isaac Lab method, but if the targets include IK joints, the given envs switch back to joint
        control (IK is no longer applied to them until the next :meth:`set_ee_pose_target`).
        Targets of other joints only (e.g., gripper fingers) don't affect IK.

        Note:
            ``env_ids`` should be a tensor (or None), like for the Isaac Lab method.
        """
        self._init_ik_controller()
        self.articulation.set_joint_position_target_index(target=target, joint_ids=joint_ids, env_ids=env_ids)
        if self._includes_ik_joints(joint_ids):
            self._cartesian_mask[slice(None) if env_ids is None else env_ids] = False

    def set_joint_position_target_mask(
        self, *, target: torch.Tensor, joint_mask: wp.array | None = None, env_mask: wp.array | None = None
    ):
        """Like :meth:`set_joint_position_target_index`, with the joints and envs given as boolean masks."""
        self._init_ik_controller()
        self.articulation.set_joint_position_target_mask(target=target, joint_mask=joint_mask, env_mask=env_mask)
        joint_ids = None if joint_mask is None else wp.to_torch(joint_mask).nonzero().flatten()
        if self._includes_ik_joints(joint_ids):
            if env_mask is None:
                self._cartesian_mask[:] = False
            else:
                self._cartesian_mask[wp.to_torch(env_mask)] = False

    def set_joint_position_target(
        self, target: torch.Tensor, joint_ids: Sequence[int] | slice | None = None, env_ids: Sequence[int] | None = None
    ):
        """Deprecated name of :meth:`set_joint_position_target_index`, as in Isaac Lab."""
        self.set_joint_position_target_index(target=target, joint_ids=joint_ids, env_ids=env_ids)

    def _includes_ik_joints(self, joint_ids: Sequence[int] | slice | None) -> bool:
        if joint_ids is None or isinstance(joint_ids, slice):
            return True
        if isinstance(joint_ids, torch.Tensor):
            joint_ids = joint_ids.tolist()
        return not self._ik_joint_set.isdisjoint(joint_ids)

    def _ee_jacobian_b(self) -> torch.Tensor:
        """Jacobian of the controlled frame (incl. offset) in the robot root frame, shape (N, 6, len(ik_joints))."""
        jacobian = self.data.body_link_jacobian_w.torch[:, self._jacobi_body_idx][:, :, self._jacobi_joint_ids]
        # rotate jacobian from world into base frame
        base_rot_matrix = math_utils.matrix_from_quat(math_utils.quat_inv(self.data.root_quat_w.torch))
        jacobian = jacobian.clone()
        jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])

        # account for the offset of the controlled frame: v_ee = v_body + w x r (r = offset in root frame)
        body_pos_b, body_quat_b = self._body_pose_b()
        offset_b = math_utils.quat_apply(body_quat_b, self._ee_pos_offset)
        jacobian[:, 0:3, :] -= torch.bmm(math_utils.skew_symmetric_matrix(offset_b), jacobian[:, 3:, :])
        return jacobian

    def compute_ik_joint_targets(self) -> torch.Tensor:
        """Joint position targets of the IK joints for the current cartesian command, shape (N, len(ik_joints))."""
        self._init_ik_controller()
        jacobian = self._ee_jacobian_b()
        ee_pos_b, ee_quat_b = self.ee_pose_b
        joint_pos = self.data.joint_pos.torch[:, self._ik_joint_ids]
        return self._ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)

    def _apply_ik_targets(self):
        """Set the joint position targets of the envs which are in cartesian control (no-op for the others)."""
        self._init_ik_controller()
        if self._cartesian_mask.any():
            joint_pos_des = self.compute_ik_joint_targets()
            ids = torch.nonzero(self._cartesian_mask).squeeze(-1)
            self.articulation.set_joint_position_target_index(
                target=joint_pos_des[ids], joint_ids=self._ik_joint_ids, env_ids=ids
            )

    def _add_gelpad_checkbox(self):
        """Adds the gelpad checkbox to Newton viewers, once the visualizers exist (they are created after the robot)."""
        # lazy import: must not be imported before the simulation app is launched
        from isaaclab.sim import SimulationContext

        visualizers = SimulationContext.instance().visualizers
        if visualizers:
            add_newton_gelpad_checkbox(visualizers, self.cfg.newton_gelpad_checkbox)
            self._gelpad_checkbox_pending = False

    def write_data_to_sim(self):
        if self._gelpad_checkbox_pending:
            self._add_gelpad_checkbox()
        if self._workspace_vis_pending:
            limits, root_pose_w = self.cfg.workspace_limits, self.data.root_pose_w.torch
            lower, upper = (root_pose_w.new_tensor(corner) for corner in (limits.pos_min, limits.pos_max))
            # the box of a fixed base robot does not move, so it is set only once
            self._workspace_vis_pending = not self._workspace_vis.update(lower, upper, root_pose_w)
        self._apply_ik_targets()
        self.articulation.write_data_to_sim()

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None):
        self.articulation.reset(env_ids, env_mask)
        self._init_ik_controller()
        if env_mask is not None:
            env_ids = wp.to_torch(env_mask).nonzero().flatten()
        self._ik_controller.reset(env_ids)
        self._cartesian_mask[slice(None) if env_ids is None else env_ids] = False
        self.workspace_violation[slice(None) if env_ids is None else env_ids] = False

    def move_robot_till_target_reached(
        self,
        sim_context,
        dt: float,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        render: bool = False,
        time_budget: float = 0.25,
        tolerance: float = 1e-3,
    ) -> bool:
        """Step the simulation until the IK joints are close to their targets (or the time budget is used up).

        Useful for resets with natural movement (e.g., UIPC, real envs) instead of teleporting.
        Note: only this robot's data is updated, other scene entities (such as rigid objects or cameras) are not.

        Returns:
            True if the target was reached within the budget.
        """
        if env_ids is None:
            env_ids = slice(None)
        elapsed = 0.0
        while elapsed < time_budget:
            self.write_data_to_sim()
            sim_context.step(render)
            self.update(dt)
            elapsed += dt
            err = (
                self.data.joint_pos_target.torch[env_ids][:, self._ik_joint_ids]
                - self.data.joint_pos.torch[env_ids][:, self._ik_joint_ids]
            ).abs()
            if err.max() < tolerance:
                return True
        return False
