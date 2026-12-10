from __future__ import annotations

import torch

from isaaclab.assets import RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.utils.math import sample_uniform

from tacex import GelSightSensor, TacExRobot

from .ball_roll_base_env_cfg import BallRollingEnvCfg


class BallRollingEnv(DirectRLEnv):
    cfg: BallRollingEnvCfg

    def __init__(self, cfg: BallRollingEnvCfg, render_mode: str | None = None, **kwargs):
        # the run scripts swap these out in the env cfg, the scene creates them
        cfg.scene.robot = cfg.robot
        cfg.scene.ball = cfg.ball
        cfg.scene.gsmini = cfg.gsmini
        super().__init__(cfg, render_mode, **kwargs)

        self._robot: TacExRobot = self.scene["robot"]
        self.object: RigidObject = self.scene["ball"]
        self.gsmini: GelSightSensor = self.scene["gsmini"]

        # ee orientation should always be (1,0,0,0), i.e. (x,y,z,w)
        self._ee_target_quat = torch.tensor([1, 0, 0, 0], device=self.device, dtype=torch.float32).repeat(
            self.num_envs, 1
        )
        self._ee_target_pos = torch.zeros((self.num_envs, 3), device=self.device)

        # Define goals for the end effector of the franka arm by adding offsets to the current ball position
        # (for moving ee and ball in a specific pattern)
        ball_radius = self.cfg.ball_radius
        gel_length = self.cfg.gsmini.gelpad_dimensions.length
        gel_width = self.cfg.gsmini.gelpad_dimensions.width
        gel_height = self.cfg.gsmini.gelpad_dimensions.height
        z_offset = ball_radius - gel_height / 2

        above_ball = torch.tensor([0, 0, ball_radius * 2], device=self.device)
        center = torch.tensor([0, 0, z_offset], device=self.device)
        backward = torch.tensor([-gel_length / 2, 0, z_offset], device=self.device)
        forward = torch.tensor([gel_length, 0, z_offset], device=self.device)
        left = torch.tensor([0, gel_width / 2, z_offset], device=self.device)
        right = torch.tensor([0, -gel_width, z_offset], device=self.device)

        self.pattern_offsets = [
            above_ball,  # first, place ee above ball
            center,  # then ee to the center of the ball, so that there is contact
            backward,  # move ee backwards
            forward,
            center,  # back to the center
            left,  # move ee to the left
            right,
            # repeat pattern
            center,
            backward,  # move ee backwards
            forward,
            center,  # back to the center
            left,  # move ee to the left
            right,
            center,
        ]
        # Track the given command
        self.current_goal_idx = 0
        self.num_step_goal_change = 50
        self.step_count = 0

        # add handle for debug visualization (this is set to a valid handle inside set_debug_vis)
        self.set_debug_vis(self.cfg.debug_vis)

    # MARK: pre-physics step calls

    def _pre_physics_step(self, actions: torch.Tensor):
        # update movement pattern according to the ball position
        ball_pos = self.object.data.root_link_pos_w.torch - self.scene.env_origins
        # change goal
        if self.step_count % self.num_step_goal_change == 0:
            self.current_goal_idx = (self.current_goal_idx + 1) % len(self.pattern_offsets)
        self._ee_target_pos[:] = ball_pos + self.pattern_offsets[self.current_goal_idx]

        # add some randomization for diverse tactile signals
        self._ee_target_pos[:, :2] += sample_uniform(-0.002, 0.002, (self.num_envs, 2), self.device)
        self._robot.set_ee_pose_target(self._ee_target_pos, self._ee_target_quat)

    def _apply_action(self):
        # IK is applied by the robot in write_data_to_sim; here only the hand rotation test needs custom joint targets
        if self.current_goal_idx == 3 or self.current_goal_idx == 4:
            joint_pos_des = self._robot.compute_ik_joint_targets()
            joint_pos_des[:, 6] = -joint_pos_des[:, 6]  # joint with id 6 = hand
            self._robot.set_joint_position_target_index(target=joint_pos_des, joint_ids=self._robot.ik_joint_ids)

        self.step_count += 1

    # post-physics step calls

    # MARK: dones
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        pass

    # MARK: rewards
    def _get_rewards(self) -> torch.Tensor:
        pass

    def _reset_idx(self, env_ids: torch.Tensor | None):
        super()._reset_idx(env_ids)

        obj_pose = self.object.data.default_root_pose.torch[env_ids].clone()
        obj_pose[:, :3] += self.scene.env_origins[env_ids]
        self.object.write_root_pose_to_sim_index(root_pose=obj_pose, env_ids=env_ids)
        self.object.write_root_velocity_to_sim_index(
            root_velocity=self.object.data.default_root_vel.torch[env_ids].clone(), env_ids=env_ids
        )

        # reset robot state
        joint_pos = self._robot.data.default_joint_pos.torch[env_ids].clone()
        self._robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
        self._robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=env_ids)

        # reset goal
        self.current_goal_idx = 0

    # MARK: observations
    def _get_observations(self) -> dict:
        pass
