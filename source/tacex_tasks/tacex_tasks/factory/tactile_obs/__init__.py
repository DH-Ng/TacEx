import gymnasium as gym

from .. import agents
from .factory_tactile_depth_env import FactoryTactileDepthEnv
from .factory_tactile_depth_env_cfg import (
    FactoryTaskGearMeshTactileDepthCfg,
    FactoryTaskNutThreadTactileDepthCfg,
    FactoryTaskPegInsertTactileDepthCfg,
    FactoryTaskPegInsertTactileDepthPlayCfg,
)
from .factory_tactile_depth_single_sensor_env import FactoryTactileDepthSingleEnv
from .factory_tactile_depth_single_sensor_env_cfg import (
    FactoryTaskGearMeshTactileDepthSingleCfg,
    FactoryTaskNutThreadTactileDepthSingleCfg,
    FactoryTaskPegInsertTactileDepthSingleCfg,
    FactoryTaskPegInsertTactileDepthSinglePlayCfg,
)
from .factory_tactile_env import FactoryTactileEnv
from .factory_tactile_env_cfg import (
    FactoryTaskGearMeshTactileCfg,
    FactoryTaskNutThreadTactileCfg,
    FactoryTaskPegInsertTactileCfg,
    FactoryTaskPegInsertTactilePlayCfg,
)
from .factory_tactile_single_sensor_env import FactoryTactileSingleEnv
from .factory_tactile_single_sensor_env_cfg import (
    FactoryTaskGearMeshTactilePoseCfg,
    FactoryTaskGearMeshTactilePosePlayCfg,
    FactoryTaskGearMeshTactileSingleCfg,
    FactoryTaskNutThreadTactilePoseCfg,
    FactoryTaskNutThreadTactilePosePlayCfg,
    FactoryTaskNutThreadTactileSingleCfg,
    FactoryTaskPegInsertTactilePoseCfg,
    FactoryTaskPegInsertTactilePosePlayCfg,
    FactoryTaskPegInsertTactileSingleCfg,
    FactoryTaskPegInsertTactileSinglePlayCfg,
)

# ---
# Register Gym environments.
# ---

# isaaclab -p ./scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-PegInsert-Direct-Tactile-v0 --num_envs 128 --enable_cameras agent.params.config.full_experiment_name=peg_insert_tactile
gym.register(
    id="TacEx-Factory-PegInsert-Direct-Tactile-v0",
    entry_point=f"{__name__}.factory_tactile_env:FactoryTactileEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": FactoryTaskPegInsertTactileCfg,
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_tactile_cfg.yaml",
    },
)

# isaaclab -p ./scripts/reinforcement_learning/rl_games/play.py --task TacEx-Factory-PegInsert-Direct-Tactile-Play-v0 --num_envs 128 --enable_cameras --checkpoint
gym.register(
    id="TacEx-Factory-PegInsert-Direct-Tactile-Play-v0",
    entry_point=f"{__name__}.factory_tactile_env:FactoryTactileEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": FactoryTaskPegInsertTactilePlayCfg,
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_tactile_cfg.yaml",
    },
)

# isaaclab -p ./scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-GearInsert-Direct-Tactile-v0 --num_envs 128 --enable_cameras agent.params.config.full_experiment_name=gear_insert_tactile
gym.register(
    id="TacEx-Factory-GearInsert-Direct-Tactile-v0",
    entry_point=f"{__name__}.factory_tactile_env:FactoryTactileEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": FactoryTaskGearMeshTactileCfg,
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_tactile_cfg.yaml",
    },
)

# isaaclab -p ./scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-NutThread-Direct-Tactile-v0 --num_envs 64 --enable_cameras agent.params.config.full_experiment_name=nut_thread_tactile
gym.register(
    id="TacEx-Factory-NutThread-Direct-Tactile-v0",
    entry_point=f"{__name__}.factory_tactile_env:FactoryTactileEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": FactoryTaskNutThreadTactileCfg,
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_tactile_nut_cfg.yaml",
    },
)

# --- Single Sensor envs
# isaaclab -p ./scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-PegInsert-Direct-Tactile-Single-v0 --num_envs 128 --enable_cameras agent.params.config.full_experiment_name=peg_insert_tactile_single_sensor
gym.register(
    id="TacEx-Factory-PegInsert-Direct-Tactile-Single-v0",
    entry_point=f"{__name__}.factory_tactile_single_sensor_env:FactoryTactileSingleEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": FactoryTaskPegInsertTactileSingleCfg,
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_tactile_cfg.yaml",
    },
)

gym.register(
    id="TacEx-Factory-PegInsert-Direct-Tactile-Single-Play-v0",
    entry_point=f"{__name__}.factory_tactile_single_sensor_env:FactoryTactileSingleEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": FactoryTaskPegInsertTactileSinglePlayCfg,
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_tactile_cfg.yaml",
    },
)

# --- Contact depth/mask envs (use env.tactile_mode=mask for masks)
# isaaclab -p ./scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-PegInsert-Direct-TactileDepth-v0 --num_envs 128 --enable_cameras agent.params.config.full_experiment_name=peg_insert_tactile_depth
for task_name, env_cfg, agent_cfg in (
    ("PegInsert-Direct-TactileDepth", FactoryTaskPegInsertTactileDepthCfg, "rl_games_ppo_tactile_cfg"),
    ("PegInsert-Direct-TactileDepth-Play", FactoryTaskPegInsertTactileDepthPlayCfg, "rl_games_ppo_tactile_cfg"),
    ("GearInsert-Direct-TactileDepth", FactoryTaskGearMeshTactileDepthCfg, "rl_games_ppo_tactile_cfg"),
    ("NutThread-Direct-TactileDepth", FactoryTaskNutThreadTactileDepthCfg, "rl_games_ppo_tactile_nut_cfg"),
):
    gym.register(
        id=f"TacEx-Factory-{task_name}-v0",
        entry_point=f"{__name__}.factory_tactile_depth_env:FactoryTactileDepthEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": env_cfg,
            "rl_games_cfg_entry_point": f"{agents.__name__}:{agent_cfg}.yaml",
        },
    )

# --- Contact depth/mask envs with the right sensor only
# isaaclab -p ./scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-PegInsert-Direct-TactileDepth-Single-v0 --num_envs 128 --enable_cameras agent.params.config.full_experiment_name=peg_insert_tactile_depth_single
for task_name, env_cfg, agent_cfg in (
    ("PegInsert-Direct-TactileDepth-Single", FactoryTaskPegInsertTactileDepthSingleCfg, "rl_games_ppo_tactile_cfg"),
    (
        "PegInsert-Direct-TactileDepth-Single-Play",
        FactoryTaskPegInsertTactileDepthSinglePlayCfg,
        "rl_games_ppo_tactile_cfg",
    ),
    ("GearInsert-Direct-TactileDepth-Single", FactoryTaskGearMeshTactileDepthSingleCfg, "rl_games_ppo_tactile_cfg"),
    ("NutThread-Direct-TactileDepth-Single", FactoryTaskNutThreadTactileDepthSingleCfg, "rl_games_ppo_tactile_nut_cfg"),
):
    gym.register(
        id=f"TacEx-Factory-{task_name}-v0",
        entry_point=f"{__name__}.factory_tactile_depth_single_sensor_env:FactoryTactileDepthSingleEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": env_cfg,
            "rl_games_cfg_entry_point": f"{agents.__name__}:{agent_cfg}.yaml",
        },
    )

# --- Right sensor with a frozen, pretrained estimator (scripts/tactile_pose of TacEx-Sim2Real)
# isaaclab -p ./scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-PegInsert-Direct-TactilePose-v0 --num_envs 128 --enable_cameras env.tactile_feature_extractor.checkpoint_path=<best.pt> agent.params.config.full_experiment_name=peg_insert_tactile_pose
for task_name, env_cfg, agent_cfg in (
    ("PegInsert-Direct-TactilePose", FactoryTaskPegInsertTactilePoseCfg, "rl_games_ppo_tactile_cfg"),
    ("PegInsert-Direct-TactilePose-Play", FactoryTaskPegInsertTactilePosePlayCfg, "rl_games_ppo_tactile_cfg"),
    ("GearMesh-Direct-TactilePose", FactoryTaskGearMeshTactilePoseCfg, "rl_games_ppo_tactile_cfg"),
    ("GearMesh-Direct-TactilePose-Play", FactoryTaskGearMeshTactilePosePlayCfg, "rl_games_ppo_tactile_cfg"),
    ("NutThread-Direct-TactilePose", FactoryTaskNutThreadTactilePoseCfg, "rl_games_ppo_tactile_nut_cfg"),
    ("NutThread-Direct-TactilePose-Play", FactoryTaskNutThreadTactilePosePlayCfg, "rl_games_ppo_tactile_nut_cfg"),
):
    gym.register(
        id=f"TacEx-Factory-{task_name}-v0",
        entry_point=f"{__name__}.factory_tactile_single_sensor_env:FactoryTactileSingleEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": env_cfg,
            "rl_games_cfg_entry_point": f"{agents.__name__}:{agent_cfg}.yaml",
        },
    )
