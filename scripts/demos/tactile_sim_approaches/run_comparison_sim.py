"""Ball rolling with one robot per tactile simulation approach (Taxim, Taxim + FOTS, TacSL) in one env.

Usage:
    python scripts/demos/tactile_sim_approaches/run_comparison_sim.py --viz kit
    python scripts/demos/tactile_sim_approaches/run_comparison_sim.py --viz kit --approaches taxim tacsl --randomize
"""

from __future__ import annotations

import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Compare the tactile simulation approaches in one scene.")
parser.add_argument(
    "--approaches",
    nargs="+",
    choices=["taxim", "fots", "tacsl"],
    default=["taxim", "fots", "tacsl"],
    help="One robot per approach, placed next to each other in this order (towards +y).",
)
parser.add_argument(
    "--debug_vis",
    default=True,
    action=argparse.BooleanOptionalAction,
    help="If tactile images should shown in Isaac.",
)
parser.add_argument(
    "--randomize",
    action="store_true",
    help="Randomize the end effector motion and the sensor outputs (image/marker augmentation, latency).",
)
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

# launch omniverse app
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

import traceback

import carb
from envs.ball_roll_comparison_env import BallRollingComparisonEnv, BallRollingComparisonEnvCfg
from envs.utils import run_simulator


def main():
    """Main function."""
    env_cfg = BallRollingComparisonEnvCfg()
    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.approaches = list(dict.fromkeys(args_cli.approaches))
    env_cfg.sensor_debug_vis = args_cli.debug_vis
    env_cfg.randomize_motion = args_cli.randomize
    env_cfg.randomize_sensors = args_cli.randomize
    env_cfg.viewer.eye = (2.4, 0.0, 1.0)
    env_cfg.viewer.lookat = (0.0, 0.0, 0.1)

    env = BallRollingComparisonEnv(env_cfg)

    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulator(env=env, simulation_app=simulation_app)


if __name__ == "__main__":
    try:
        # run the main execution
        main()
    except Exception as err:
        carb.log_error(err)
        carb.log_error(traceback.format_exc())
        raise
    finally:
        # close sim apply
        simulation.close()
