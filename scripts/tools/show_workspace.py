"""Show the workspace limits of the Franka with GelSight gripper in the Newton viewer, to tune them.

The end effector follows a target which circles around and partly outside the box, so it can be seen where the limits
stop it.

    uv run python scripts/tools/show_workspace.py --viz newton_gl --pos_min 0.35 -0.2 0.05 --pos_max 0.65 0.2 0.35
"""

import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--pos_min", type=float, nargs=3, default=(0.35, -0.2, 0.05), help="Lower box corner [m].")
parser.add_argument("--pos_max", type=float, nargs=3, default=(0.65, 0.2, 0.35), help="Upper box corner [m].")
parser.add_argument("--max_tilt", type=float, default=30.0, help="Largest tilt of the gripper [deg].")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--steps", type=int, default=0, help="Stop after this many steps. 0: run until closed.")
add_launcher_args(parser)
args_cli = parser.parse_args()

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))

"""Rest everything follows."""

import math

import torch
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

from tacex import TacExRobotCfg
from tacex.workspace_limits import WorkspaceLimitsCfg
from tacex_assets.robots.franka.franka_gsmini_gripper_rigid import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG

DT = 0.01


def main():
    device = args_cli.device or "cuda:0"
    # Newton ignores disable_gravity of the arm, so gravity is turned off for the whole scene
    physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(njmax=200, nconmax=50, integrator="implicitfast"))
    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(dt=DT, device=device, physics=physics, gravity=(0.0, 0.0, 0.0))
    )
    sim.set_camera_view(eye=(1.4, 1.0, 0.8), target=(0.45, 0.0, 0.2))

    limits = WorkspaceLimitsCfg(
        pos_min=tuple(args_cli.pos_min), pos_max=tuple(args_cli.pos_max), max_tilt=math.radians(args_cli.max_tilt)
    )
    scene_cfg = InteractiveSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)
    scene_cfg.ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    scene_cfg.light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
    scene_cfg.robot = TacExRobotCfg.from_articulation_cfg(
        FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        workspace_limits=limits,
        newton_workspace_checkbox=True,
    )
    scene = InteractiveScene(scene_cfg)
    robot = scene["robot"]
    sim.reset()

    # gripper pointing down
    quat = torch.tensor((1.0, 0.0, 0.0, 0.0), device=device).repeat(args_cli.num_envs, 1)
    lower, upper = (torch.tensor(corner, device=device) for corner in (limits.pos_min, limits.pos_max))
    center, radius = 0.5 * (lower + upper), 0.75 * (upper - lower)

    step = 0
    while args_cli.steps == 0 or step < args_cli.steps:
        phase = 2.0 * math.pi * step * DT / 8.0
        offset = torch.tensor((math.cos(phase), math.sin(phase), math.sin(0.5 * phase)), device=device)
        target = (center + radius * offset).repeat(args_cli.num_envs, 1)
        robot.set_ee_pose_target(target, quat)

        scene.write_data_to_sim()
        sim.step()
        scene.update(DT)
        step += 1

        if step % 100 == 0:
            ee_pos = robot.ee_pose_b[0][0]
            outside = torch.maximum(lower - ee_pos, ee_pos - upper).max().item()
            print(
                f"step {step}: target {[round(v, 3) for v in target[0].tolist()]}"
                f" ee {[round(v, 3) for v in ee_pos.tolist()]}"
                f" violated {bool(robot.workspace_violation[0])} ee outside box by {max(outside, 0.0) * 1000:.1f} mm",
                flush=True,
            )
        if sim.visualizers and not any(viz.is_running() for viz in sim.visualizers):
            break


if __name__ == "__main__":
    main()
    simulation.close()
