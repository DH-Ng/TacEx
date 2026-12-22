"""Ball rolling with a GelSight Mini on Newton physics without Kit: the depth of the sensor is ray cast.

The Franka rolls a ball over the plate with its sensor, in the pattern of
``scripts/demos/tactile_sim_approaches/run_taxim_sim.py`` (PhysX, RTX camera). The Taxim images are shown in the
"Tactile" section of the Newton viewer.

Differences to the PhysX demo, without which the ball is flicked away: the arm moves to the next point of the pattern at
``OFFSET_SPEED`` instead of jumping there, and it does not twist the wrist.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tactile_sim_approaches"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument(
    "--steps", type=int, default=0, help="Stop after N steps (0: run until closed, without a viewer one pattern)."
)
parser.add_argument("--save_dir", type=Path, default=None, help="Save the tactile image of env 0 every 25 steps.")
add_launcher_args(parser)
args_cli = parser.parse_args()

OFFSET_SPEED = 0.03  # [m/s] of the end effector relative to the ball


def main():
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=200, nconmax=100, cone="elliptic", impratio=10.0, integrator="implicitfast"),
        num_substeps=4,
    )
    from envs.ball_roll_base_env_cfg import BallRollingEnvCfg

    env_cfg = BallRollingEnvCfg()
    env_cfg.sim.physics = physics
    env_cfg.viewer.eye = (1.1, -0.5, 0.45)
    env_cfg.viewer.lookat = (0.45, 0.0, 0.15)
    with launch_simulation(env_cfg, args_cli):
        run(env_cfg)


def run(env_cfg):
    import cv2
    import torch
    from envs.ball_roll_base_env import BallRollingEnv
    from envs.sensor_configs import TAXIM_CFG

    camera = TAXIM_CFG.sensor_camera_cfg.replace(raycast_surface="object")
    env_cfg.gsmini = TAXIM_CFG.replace(sensor_camera_cfg=camera, debug_vis=True, update_period=0.0)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.debug_vis = False
    # Newton ignores disable_gravity of the arm links, which would make the arm sag: the ball gets its weight below
    env_cfg.sim.gravity = (0.0, 0.0, 0.0)

    class RollingEnv(BallRollingEnv):
        """Moves smoothly between the points of the pattern."""

        offset = None

        def _pre_physics_step(self, actions):
            if self.step_count % self.num_step_goal_change == 0:
                self.current_goal_idx = (self.current_goal_idx + 1) % len(self.pattern_offsets)
            goal = self.pattern_offsets[self.current_goal_idx]
            if self.offset is None:
                self.offset = goal.clone()
            delta = goal - self.offset
            self.offset = self.offset + delta * min(
                1.0, OFFSET_SPEED * self.physics_dt / max(float(delta.norm()), 1e-9)
            )
            for robot, ball in zip(self.robots, self.objects):
                ball_pos = ball.data.root_link_pos_w.torch - robot.data.root_link_pos_w.torch
                robot.set_ee_pose_target(ball_pos + self.offset, self._ee_target_quat)

        def _apply_action(self):
            self.step_count += 1

    env = RollingEnv(env_cfg)
    ball, sensor = env.scene["ball"], env.scene["gsmini"]
    # show the tactile images of env 0, others can be selected in the "Tactile" section of the viewer
    sensor._prim_view.prims[0].GetAttribute("debug_tactile_rgb").Set(True)

    def reset():
        env.reset()
        env.offset, env.step_count = None, 0
        # clearing the wrenches is part of the reset
        weight = -9.81 * ball.data.body_mass.torch.view(env.num_envs, 1, 1)
        force = torch.cat([torch.zeros(env.num_envs, 1, 2, device=env.device), weight], dim=-1)
        ball.permanent_wrench_composer.set_forces_and_torques_index(forces=force.contiguous(), is_global=True)

    if args_cli.save_dir is not None:
        args_cli.save_dir.mkdir(parents=True, exist_ok=True)

    pattern_steps = len(env.pattern_offsets) * env.num_step_goal_change
    viewer = env.sim.has_active_visualizers()
    steps = args_cli.steps or (0 if viewer else pattern_steps)
    count = 0
    while (steps == 0 or count < steps) and (not viewer or env.sim.has_active_visualizers()):
        if count % pattern_steps == 0:
            reset()
        env._pre_physics_step(None)
        env._apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt=env.physics_dt)
        env.sim.render()
        sensor.update(env.physics_dt, force_recompute=True)

        if count % 25 == 0:
            height = sensor.data.output["height_map"][0]
            x, y, z = (ball.data.root_link_pos_w.torch[0] - env.scene.env_origins[0]).tolist()
            print(f"[INFO] step {count:4d}: ball ({x:+.3f}, {y:+.3f}, {z:+.3f}) m, indentation {-height.min():.2f} mm")
            if args_cli.save_dir is not None:
                image = sensor.data.output["tactile_rgb"][0].cpu().numpy()
                image = (image * 255 if image.max() <= 1.0 else image).clip(0, 255).astype("uint8")
                cv2.imwrite(str(args_cli.save_dir / f"{count:04d}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        count += 1
    env.close()


if __name__ == "__main__":
    main()
