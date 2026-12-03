# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import torch

import carb
import isaacsim.core.utils.torch as torch_utils

import isaaclab.sim as sim_utils
from isaaclab.sim.schemas import modify_rigid_body_properties
from isaaclab.sim.spawners.materials import spawn_rigid_body_material

from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import axis_angle_from_quat


from isaaclab.sensors import FrameTransformer, FrameTransformerCfg, OffsetCfg
from isaaclab.markers.config import FRAME_MARKER_CFG

from . import factory_control, factory_utils
from .factory_env import FactoryEnv
from .factory_ik_joint_control_env_cfg import FactoryIKJointControlEnvCfg


class FactoryIKJointControlEnv(FactoryEnv):
    """Factory Env, but instead of using Factory Torque Control, Isaac Lab differentialbe IK controller is used.

    The generate_ctrl_signals() method does not compute joint torques.generate_ctrl_signal, but
    computes the target joint positions directily based on the crtl_target_fingertip pose with Isaac Lab IK controller.

    The rest of the Env is the same as the TacEx factory env.

    Args:
        FactoryEnv (_type_): _description_

    Returns:
        _type_: _description_
    """

    cfg: FactoryIKJointControlEnvCfg

    def __init__(
        self, cfg: FactoryIKJointControlEnvCfg, render_mode: str | None = None, **kwargs
    ):
        super().__init__(cfg, render_mode, **kwargs)

    def generate_ctrl_signals(
        self,
        ctrl_target_fingertip_midpoint_pos,
        ctrl_target_fingertip_midpoint_quat,
        ctrl_target_gripper_dof_pos,
    ):
        """Get Jacobian. Set Franka DOF position targets (fingers) or DOF torques (arm)."""
        # self.joint_torque, self.applied_wrench = factory_control.compute_dof_torque(
        #     cfg=self.cfg,
        #     dof_pos=self.joint_pos,
        #     dof_vel=self.joint_vel,
        #     fingertip_midpoint_pos=self.fingertip_midpoint_pos,
        #     fingertip_midpoint_quat=self.fingertip_midpoint_quat,
        #     fingertip_midpoint_linvel=self.fingertip_midpoint_linvel,
        #     fingertip_midpoint_angvel=self.fingertip_midpoint_angvel,
        #     jacobian=self.fingertip_midpoint_jacobian,
        #     arm_mass_matrix=self.arm_mass_matrix,
        #     ctrl_target_fingertip_midpoint_pos=ctrl_target_fingertip_midpoint_pos,
        #     ctrl_target_fingertip_midpoint_quat=ctrl_target_fingertip_midpoint_quat,
        #     task_prop_gains=self.task_prop_gains,
        #     task_deriv_gains=self.task_deriv_gains,
        #     device=self.device,
        #     dead_zone_thresholds=self.dead_zone_thresholds,
        # )

        # # set target for gripper joints to use physx's PD controller
        # self.ctrl_target_joint_pos[:, 7:9] = ctrl_target_gripper_dof_pos
        # self.joint_torque[:, 7:9] = 0.0

        # self._robot.set_joint_position_target(self.ctrl_target_joint_pos)
        # self._robot.set_joint_effort_target(self.joint_torque)

        # --- instead of factory torque control, use the IK of the TacExRobot (solved in its write_data_to_sim)
        self.ctrl_target_joint_pos[:, 7:9] = ctrl_target_gripper_dof_pos
        self._robot.set_joint_position_target(self.ctrl_target_joint_pos[:, 7:9], joint_ids=[7, 8])
        self._robot.set_ee_pose_target(ctrl_target_fingertip_midpoint_pos, ctrl_target_fingertip_midpoint_quat)

    def set_pos_inverse_kinematics(
        self,
        ctrl_target_fingertip_midpoint_pos,
        ctrl_target_fingertip_midpoint_quat,
        env_ids,
    ):
        """Set robot joint position using DLS IK."""
        ik_time = 0.0
        while ik_time < 0.25:
            # Compute error to target.
            pos_error, axis_angle_error = factory_control.get_pose_error(
                fingertip_midpoint_pos=self.fingertip_midpoint_pos[env_ids],
                fingertip_midpoint_quat=self.fingertip_midpoint_quat[env_ids],
                ctrl_target_fingertip_midpoint_pos=ctrl_target_fingertip_midpoint_pos[
                    env_ids
                ],
                ctrl_target_fingertip_midpoint_quat=ctrl_target_fingertip_midpoint_quat[
                    env_ids
                ],
                jacobian_type="geometric",
                rot_error_type="axis_angle",
            )

            # delta_hand_pose = torch.cat((pos_error, axis_angle_error), dim=-1)

            # # Solve DLS problem.
            # delta_dof_pos = factory_control.get_delta_dof_pos(
            #     delta_pose=delta_hand_pose,
            #     ik_method="dls",
            #     jacobian=self.fingertip_midpoint_jacobian[env_ids],
            #     device=self.device,
            # )
            # self.joint_pos[env_ids, 0:7] += delta_dof_pos[:, 0:7]
            # self.joint_vel[env_ids, :] = torch.zeros_like(self.joint_pos[env_ids,])

            # ---
            self._robot.set_ee_pose_target(
                ctrl_target_fingertip_midpoint_pos[env_ids],
                ctrl_target_fingertip_midpoint_quat[env_ids],
                env_ids=env_ids,
            )
            joint_pos_des = self._robot.compute_ik_joint_targets()
            self.joint_pos[env_ids, 0:7] = joint_pos_des[env_ids, :7]
            # ---

            self.ctrl_target_joint_pos[env_ids, 0:7] = self.joint_pos[env_ids, 0:7]
            # Update dof state.
            self._robot.write_joint_state_to_sim(self.joint_pos, self.joint_vel)
            self._robot.set_joint_position_target(self.ctrl_target_joint_pos[env_ids], env_ids=env_ids)

            # Simulate and update tensors.
            self.step_sim_no_action()
            ik_time += self.physics_dt

        return pos_error, axis_angle_error

    def _set_franka_to_default_pose(self, joints, env_ids):
        """Return Franka to its default joint position."""
        gripper_width = self.cfg_task.held_asset_cfg.diameter / 2 * 1.25
        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_pos[:, 7:] = gripper_width  # MIMIC
        joint_pos[:, :7] = torch.tensor(joints, device=self.device)[None, :]
        joint_vel = torch.zeros_like(joint_pos)
        joint_effort = torch.zeros_like(joint_pos)
        self.ctrl_target_joint_pos[env_ids, :] = joint_pos
        self._robot.set_joint_position_target(
            self.ctrl_target_joint_pos[env_ids], env_ids=env_ids
        )
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
        self._robot.reset()
        # self._robot.set_joint_effort_target(joint_effort, env_ids=env_ids)

        self.step_sim_no_action()
