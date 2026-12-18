# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Isaac Lab's NIST Factory assembly tasks with the Franka with GelSight Mini gripper."""

import gymnasium as gym

gym.register(
    id="TacEx-Assembly-NIST-Franka-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AssemblyEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg:FactoryPPORunnerCfg",
    },
)

gym.register(
    id="TacEx-Assembly-Grasped-Franka-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.insertion_env_cfg:InsertionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.insertion_ppo_cfg:InsertionPPORunnerCfg",
    },
)
