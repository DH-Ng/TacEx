# Direct Env implementation of the Reaching Task.
# A Franka panda with GelSight Minis on its gripper tries to reach a target pose.
#
# Actions are delta poses and the robots is controlled via relative IK.

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.controllers.differential_ik import DifferentialIKController
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG

from .franka_reach_env_cfg import ReachEnvCfg


class ReachEnv(DirectRLEnv):
    """RL env in which the robot has to reach a goal pose.

    Quaternions are in (x, y, z, w) order.
    """

    # pre-physics step calls
    #   |-- _pre_physics_step(action)
    #   |-- _apply_action()
    # post-physics step calls
    #   |-- _get_dones()
    #   |-- _get_rewards()
    #   |-- _reset_idx(env_ids)
    #   |-- _get_observations()

    cfg: ReachEnvCfg

    def __init__(self, cfg: ReachEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self._robot: Articulation = self.scene["robot"]

        # --- For IK actions ---

        # create the differential IK controller
        self._ik_controller = DifferentialIKController(
            cfg=self.cfg.ik_controller_cfg, num_envs=self.num_envs, device=self.device
        )

        # fingers are not part of the IK chain: hold them at their default (open) position
        self._finger_joint_ids, _ = self._robot.find_joints("panda_finger_joint.*")

        body_ids, _ = self._robot.find_bodies("TCP")
        # save only the first body index
        self._body_idx = body_ids[0]

        # For a fixed base robot, the frame index is one less than the body index.
        # This is because the root body is not included in the returned Jacobians.
        self._jacobi_body_idx = self._body_idx - 1

        self._ee_pos_offset = torch.tensor(self.cfg.ee_pos_offset, device=self.device).repeat(self.num_envs, 1)
        self._ee_rot_offset = torch.tensor(self.cfg.ee_rot_offset, device=self.device).repeat(self.num_envs, 1)
        # ---

        # create auxiliary variables for computing applied action, observations and rewards
        self.processed_actions = torch.zeros((self.num_envs, self._ik_controller.action_dim), device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        self._action_scale = torch.tensor(self.cfg.action_scale, device=self.device)

        # Used to move the real franka robot
        self.joint_pos_des = torch.zeros((self.num_envs, self._robot.num_joints), device=self.device)

        # create buffers for commands
        # -- commands: (x, y, z, qx, qy, qz, qw) in root frame
        self.pose_command_b = torch.zeros(self.num_envs, 7, device=self.device)
        self.pose_command_b[:, 6] = 1.0
        self.pose_command_w = self.pose_command_b.clone()

        goal_marker_cfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/goal_pose")
        goal_marker_cfg.markers["frame"].scale = (0.05, 0.05, 0.05)
        self.goal_pose_visualizer = VisualizationMarkers(goal_marker_cfg)

    # MARK: pre-physics step calls

    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions[:] = self.actions
        self.actions[:] = actions
        # preprocess actions and use them for IK
        self.processed_actions[:, :] = actions * self._action_scale

        # obtain ee positions and orientation w.r.t root (=base) frame
        ee_pos_curr_b, ee_quat_curr_b = self._compute_frame_pose()
        # set command into controller
        self._ik_controller.set_command(self.processed_actions, ee_pos_curr_b, ee_quat_curr_b)

    def _apply_action(self):
        # obtain quantities from simulation
        ee_pos_curr, ee_quat_curr = self._compute_frame_pose()
        joint_pos = self._robot.data.joint_pos.torch

        # compute the delta in joint-space
        if ee_quat_curr.norm() != 0:
            jacobian = self._compute_frame_jacobian()
            joint_pos_des = self._ik_controller.compute(ee_pos_curr, ee_quat_curr, jacobian, joint_pos)
        else:
            joint_pos_des = joint_pos.clone()

        # the IK delta is zero for the fingers, which would make the target follow the current finger position
        joint_pos_des[:, self._finger_joint_ids] = self._robot.data.default_joint_pos.torch[:, self._finger_joint_ids]
        self.joint_pos_des = joint_pos_des
        self._robot.set_joint_position_target_index(target=self.joint_pos_des)

    # post-physics step calls

    # MARK: dones
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_out = self.episode_length_buf >= self.max_episode_length - 1  # episode length limit

        return terminated, time_out

    # MARK: reset
    def _reset_idx(self, env_ids: torch.Tensor):
        # reset robot state
        joint_pos = self._robot.data.default_joint_pos.torch[env_ids]
        joint_vel = torch.zeros_like(joint_pos)
        self._robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

        # reset buffers
        super()._reset_idx(env_ids)

        # sample new pose targets
        # -- position
        r = torch.empty(len(env_ids), device=self.device)
        self.pose_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.pos_x)
        self.pose_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.pos_y)
        self.pose_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.pos_z)
        # -- orientation
        euler_angles = torch.zeros_like(self.pose_command_b[env_ids, :3])
        euler_angles[:, 0].uniform_(*self.cfg.ranges.roll)
        euler_angles[:, 1].uniform_(*self.cfg.ranges.pitch)
        euler_angles[:, 2].uniform_(*self.cfg.ranges.yaw)
        quat = math_utils.quat_from_euler_xyz(euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2])
        # make sure the quaternion has real part as positive
        self.pose_command_b[env_ids, 3:] = math_utils.quat_unique(quat)

        # transform command from base frame to simulation world frame
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = math_utils.combine_frame_transforms(
            self._robot.data.root_pos_w.torch,
            self._robot.data.root_quat_w.torch,
            self.pose_command_b[:, :3],
            self.pose_command_b[:, 3:],
        )

        self.goal_pose_visualizer.visualize(
            translations=self.pose_command_w[:, :3],
            orientations=self.pose_command_w[:, 3:],
        )

        # initial target - default position
        self.joint_pos_des[env_ids] = joint_pos
        self.actions[env_ids] = 0.0
        self.prev_actions[env_ids] = 0.0

    # MARK: rewards
    def _get_rewards(self) -> torch.Tensor:
        # obtain the desired and current ee poses
        des_pos_b = self.pose_command_b[:, :3]
        des_quat_b = self.pose_command_b[:, 3:7]
        ee_pos_b, ee_quat_b = self._compute_frame_pose()

        # Penalize tracking of the position error using L2-norm.
        distance = torch.norm(ee_pos_b - des_pos_b, dim=1)

        # Reward tracking of the position using the tanh kernel.
        fine_tracking_rew = 1 - torch.tanh(distance / self.cfg.reward_cfg["ee_pos_fine_tracking"]["std"])

        # Penalize tracking orientation error using shortest path.
        orient_tracking_rew = math_utils.quat_error_magnitude(ee_quat_b, des_quat_b)

        # Penalize the rate of change of the actions using L2 squared kernel.
        action_rate_rew = torch.sum(torch.square(self.actions - self.prev_actions), dim=1)

        return (
            distance * self.cfg.reward_cfg["ee_pos_tracking"]["weight"]
            + fine_tracking_rew * self.cfg.reward_cfg["ee_pos_fine_tracking"]["weight"]
            + orient_tracking_rew * self.cfg.reward_cfg["ee_orient_tracking"]["weight"]
            + action_rate_rew * self.cfg.reward_cfg["action_penalty"]["weight"]
        )

    # MARK: observations
    def _get_observations(self) -> dict:
        joint_pos = self._robot.data.joint_pos.torch - self._robot.data.default_joint_pos.torch
        joint_vel = self._robot.data.joint_vel.torch - self._robot.data.default_joint_vel.torch

        obs = torch.cat((joint_pos, joint_vel, self.pose_command_b, self.actions), dim=1).float()

        return {"policy": obs}

    """
    Helper Functions for IK control (from task_space_actions.py of IsaacLab).
    """

    @property
    def jacobian_w(self) -> torch.Tensor:
        return self._robot.data.body_link_jacobian_w.torch[:, self._jacobi_body_idx, :, :]

    @property
    def jacobian_b(self) -> torch.Tensor:
        # clone, since the frame offset is applied in-place afterwards
        jacobian = self.jacobian_w.clone()
        base_rot = self._robot.data.root_quat_w.torch
        base_rot_matrix = math_utils.matrix_from_quat(math_utils.quat_inv(base_rot))
        jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
        jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])
        return jacobian

    def _compute_frame_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes the ee pose in the root frame.

        Returns:
            A tuple of the body's position and orientation in the root frame.
        """
        ee_pos_w = self._robot.data.body_pos_w.torch[:, self._body_idx]
        ee_quat_w = self._robot.data.body_quat_w.torch[:, self._body_idx]

        # compute the pose of the body in the root frame
        ee_pos_b, ee_quat_b = math_utils.subtract_frame_transforms(
            self._robot.data.root_pos_w.torch, self._robot.data.root_quat_w.torch, ee_pos_w, ee_quat_w
        )

        # apply ee offset
        return math_utils.combine_frame_transforms(ee_pos_b, ee_quat_b, self._ee_pos_offset, self._ee_rot_offset)

    def _compute_frame_jacobian(self):
        """Computes the geometric Jacobian of the target frame in the root frame.

        This function accounts for the target frame offset and applies the necessary transformations to obtain
        the right Jacobian from the parent body Jacobian.
        """
        # read the parent jacobian
        jacobian = self.jacobian_b
        # account for the offset
        # -- translational part
        # v_link = v_ee + w_ee x r_link_ee = v_J_ee * q + w_J_ee * q x r_link_ee
        #        = (v_J_ee + w_J_ee x r_link_ee ) * q
        #        = (v_J_ee - r_link_ee_[x] @ w_J_ee) * q
        jacobian[:, 0:3, :] += torch.bmm(-math_utils.skew_symmetric_matrix(self._ee_pos_offset), jacobian[:, 3:, :])
        # -- rotational part
        # w_link = R_link_ee @ w_ee
        jacobian[:, 3:, :] = torch.bmm(math_utils.matrix_from_quat(self._ee_rot_offset), jacobian[:, 3:, :])

        return jacobian
