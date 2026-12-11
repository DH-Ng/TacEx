# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""
Franka reaching environment.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

# python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 2048
gym.register(
    id="TacEx-Reach-Franka-Direct-v0",
    entry_point=f"{__name__}.franka_reach_env:ReachEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_reach_env_cfg:ReachEnvCfg",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaReachPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)
