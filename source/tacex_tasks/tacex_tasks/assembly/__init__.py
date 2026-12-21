# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Isaac Lab's NIST Factory assembly tasks with the Franka with GelSight Mini gripper."""

import gymnasium as gym

gym.register(
    id="TacEx-Assembly-NIST-Franka-v0",
    entry_point=f"{__name__}.episode_video:EpisodeVideoEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:AssemblyEnvCfg",
        "rsl_rl_cfg_entry_point": "isaaclab_tasks.contrib.nist.config.agents.rsl_rl_ppo_cfg:FactoryPPORunnerCfg",
    },
)

# Run commands:
# uv run --no-sync isaaclab train --rl_library rsl_rl --task TacEx-Assembly-PegInsert-Franka-v0 --viz newton_gl physics=newton_mjwarp
# uv run --no-sync isaaclab train --rl_library rsl_rl --task TacEx-Assembly-GearMesh-Franka-v0 --viz newton_gl physics=newton_mjwarp
# uv run --no-sync isaaclab train --rl_library rsl_rl --task TacEx-Assembly-NutThread-Franka-v0 --viz newton_gl physics=newton_mjwarp


for _name, _module in (("PegInsert", "peg_insert"), ("GearMesh", "gear_mesh"), ("NutThread", "nut_thread")):
    gym.register(
        id=f"TacEx-Assembly-{_name}-Franka-v0",
        entry_point=f"{__name__}.episode_video:EpisodeVideoEnv",  # overwrites video recorder with custom one that only records episodes of env 0 (from start to reset)
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.tasks.{_module}_env_cfg:{_name}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:{_name}PPORunnerCfg",
        },
    )

# The same tasks with tactile observations (see tasks/tactile_env_cfg.py). "Tactile" trains the keypoint estimator
# during
# RL, "TactilePose" uses a frozen one (env.tactile.extractor.checkpoint_path=<best.pt>).
for _name in ("PegInsert", "GearMesh", "NutThread"):
    for _variant in ("Tactile", "TactilePose"):
        gym.register(
            id=f"TacEx-Assembly-{_name}-Franka-{_variant}-v0",
            entry_point=f"{__name__}.episode_video:EpisodeVideoEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.tasks.tactile_env_cfg:{_name}{_variant}EnvCfg",
                "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:{_name}TactilePPORunnerCfg",
            },
        )
