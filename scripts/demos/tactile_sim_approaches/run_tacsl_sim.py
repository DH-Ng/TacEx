"""Ball rolling demo with TacSL simulation.

Usage:
    python scripts/demos/tactile_sim_approaches/run_tacsl_sim.py --viz kit --randomize
"""

from __future__ import annotations

import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

# add argparse arguments
parser = argparse.ArgumentParser(
    description="Ball rolling experiment with a Franka, which is equipped with one GelSight Mini Sensor."
)
parser.add_argument("--num_envs", type=int, default=20, help="Number of environments to spawn.")
parser.add_argument("--sys", type=bool, default=True, help="If system utilization should be tracked.")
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
# parse the arguments

args_cli = parser.parse_args()
args_cli.enable_cameras = True

# launch omniverse app
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

import datetime
import json
import numpy as np
import psutil
import time
import torch
import traceback
from pathlib import Path

import carb
import pynvml
from envs.ball_roll_base_env_cfg import BallRollingEnvCfg
from envs.ball_roll_tacsl_env import BallRollingTacSLEnv
from envs.randomization import randomize_sensor_cfg
from envs.sensor_configs import TACSL_CFG
from envs.utils import run_simulator


def main():
    """Main function."""
    # Define simulation env
    env_cfg = BallRollingEnvCfg()
    env_cfg.gsmini = TACSL_CFG

    # override configurations with non-hydra CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    env_cfg.gsmini.debug_vis = args_cli.debug_vis
    env_cfg.randomize_motion = args_cli.randomize
    if args_cli.randomize:
        env_cfg.gsmini = randomize_sensor_cfg(env_cfg.gsmini)

    env = BallRollingTacSLEnv(env_cfg)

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
