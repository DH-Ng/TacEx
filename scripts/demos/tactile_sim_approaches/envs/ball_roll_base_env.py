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
        self._add_to_scene_cfg(cfg)
        super().__init__(cfg, render_mode, **kwargs)

        # one entry per robot, each with its own ball and sensor
        self.robots: list[TacExRobot] = []
        self.objects: list[RigidObject] = []
        self.sensors: dict[str, GelSightSensor] = {}
        for name, (robot, ball, sensor) in self._scene_names().items():
            self.robots.append(self.scene[robot])
            self.objects.append(self.scene[ball])
            self.sensors[name] = self.scene[sensor]

        # ee orientation should always be (1,0,0,0), i.e. (x,y,z,w)
        self._ee_target_quat = torch.tensor([1, 0, 0, 0], device=self.device, dtype=torch.float32).repeat(
            self.num_envs, 1
        )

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

    def _add_to_scene_cfg(self, cfg: BallRollingEnvCfg):
        """Adds the robot, ball and sensor to the scene cfg (the run scripts swap these out in the env cfg)."""
        cfg.scene.robot = cfg.robot
        cfg.scene.ball = cfg.ball
        cfg.scene.gsmini = cfg.gsmini

    def _scene_names(self) -> dict[str, tuple[str, str, str]]:
        """Scene names of (robot, ball, sensor) per sensor name."""
        return {"gsmini": ("robot", "ball", "gsmini")}

    # MARK: pre-physics step calls

    def _pre_physics_step(self, actions: torch.Tensor):
        # change goal
        if self.step_count % self.num_step_goal_change == 0:
            self.current_goal_idx = (self.current_goal_idx + 1) % len(self.pattern_offsets)
        offset = self.pattern_offsets[self.current_goal_idx].repeat(self.num_envs, 1)
        # the same noise for all robots, so that they do the same motion
        if self.cfg.randomize_motion:
            offset[:, :2] += sample_uniform(-0.002, 0.002, (self.num_envs, 2), self.device)

        # update movement pattern according to the ball position
        for robot, ball in zip(self.robots, self.objects):
            ball_pos = ball.data.root_link_pos_w.torch - robot.data.root_link_pos_w.torch
            robot.set_ee_pose_target(ball_pos + offset, self._ee_target_quat)

    def _apply_action(self):
        # IK is applied by the robot in write_data_to_sim; here only the hand rotation test needs custom joint targets
        if self.current_goal_idx == 3 or self.current_goal_idx == 4:
            for robot in self.robots:
                joint_pos_des = robot.compute_ik_joint_targets()
                joint_pos_des[:, 6] = -joint_pos_des[:, 6]  # joint with id 6 = hand
                robot.set_joint_position_target_index(target=joint_pos_des, joint_ids=robot.ik_joint_ids)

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

        for robot, ball in zip(self.robots, self.objects):
            obj_pose = ball.data.default_root_pose.torch[env_ids].clone()
            obj_pose[:, :3] += self.scene.env_origins[env_ids]
            ball.write_root_pose_to_sim_index(root_pose=obj_pose, env_ids=env_ids)
            ball.write_root_velocity_to_sim_index(
                root_velocity=ball.data.default_root_vel.torch[env_ids].clone(), env_ids=env_ids
            )

            # reset robot state
            joint_pos = robot.data.default_joint_pos.torch[env_ids].clone()
            robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
            robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=env_ids)

        # reset goal
        self.current_goal_idx = 0

    # MARK: observations
    def _get_observations(self) -> dict:
        pass
