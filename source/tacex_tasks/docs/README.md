# TacEx: Environment Suite

`tacex_tasks` contains the reinforcement learning environments of TacEx. They are built on Isaac Lab, follow the
[Gymnasium](https://gymnasium.farama.org) API and are registered in the Gym registry when `tacex_tasks` is imported.

List all registered environments with

```bash
isaaclab -p ./scripts/reinforcement_learning/list_envs.py
```

and train one with `scripts/reinforcement_learning/train.py`, picking an RL library (`rl_games`, `rsl_rl` or `skrl`) for
which the environment registers an agent config:

```bash
python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 2048
```

Run the commands from the root of the repository.

## Environments

| Package | Task IDs | Agents |
| --- | --- | --- |
| `reaching` | `TacEx-Reach-Franka-Direct-v0` | rl_games, rsl_rl, skrl |

The `factory` package below is the Isaac Lab 2.x implementation. It is kept as a reference and is **not registered** on
Isaac Lab 3.0.

| Package | Task IDs | Agents |
| --- | --- | --- |
| `factory` | `TacEx-Factory-<Task>-Direct-v0`, `TacEx-Factory-<Task>-Direct-IK-JointControl-v0` | rl_games |
| `factory/tactile_obs` | [see below](#factory-tasks-with-tactile-observations) | rl_games |
| `factory/marker_motion` | `TacEx-Factory-PegInsert-Direct-Tactile-Marker[-Play]-v0` | rl_games |
| `factory/uipc_env` | `TacEx-Factory-Uipc-PegInsert-Direct-v0` | rl_games |

For `factory`, `<Task>` is `PegInsert`, `GearMesh` or `NutThread`.

## Structure

Each task package holds its environments, their configs (`configclass`) and its agent configs:

```tree
tacex_tasks/reaching/
├── __init__.py                 # <- registers the environments
├── agents                      # <- learning agent configurations
├── franka_reach_env.py         # <- environment
└── franka_reach_env_cfg.py     # <- environment config
```

Environments are registered in the `__init__.py` of their package:

```python
gym.register(
    id="TacEx-Reach-Franka-Direct-v0",
    entry_point=f"{__name__}.franka_reach_env:ReachEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_reach_env_cfg:ReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaReachPPORunnerCfg",
    },
)
```

Sub-packages are imported automatically, so a new package only needs an `__init__.py` with its registrations. Configs are
loaded before the simulation app starts, so keep them in a separate module that does not import `pxr` or `omni`.

## Factory tasks with tactile observations

The policy observes two keypoints of the held object, estimated from the GelSight Minis
(`tacex_tasks/factory/tactile_obs`).

| Task | Sensors | Estimator |
| --- | --- | --- |
| `TacEx-Factory-<Task>-Direct-Tactile-v0` | both, RGB | trained during RL |
| `TacEx-Factory-PegInsert-Direct-Tactile-Single-v0` | right, RGB | trained during RL |
| `TacEx-Factory-<Task>-Direct-TactileDepth[-Single]-v0` | both / right, contact depth or mask | trained during RL |
| `TacEx-Factory-<Task>-Direct-TactilePose[-Play]-v0` | right, RGB | pretrained and frozen |

`<Task>` is `PegInsert`, `GearMesh` or `NutThread`.

`TactilePose` needs a checkpoint of `scripts/tactile_pose/train.py` in TacEx-Sim2Real:

```bash
python scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-PegInsert-Direct-TactilePose-v0 --headless \
    --enable_cameras env.tactile_feature_extractor.checkpoint_path=<best.pt>
```

Settings of all these tasks:

- `env.observation_source=ground_truth`: observe the true keypoints (baseline, no estimator)
- `env.keypoint_bias_mm`, `env.keypoint_noise_mm`: error added to the observed keypoints in simulation (per episode /
  per step). 0 by default, 1.0 / 0.3 for `TactilePose`.
- `env.grasp_ranges`: in-hand randomization (axial mm, lateral mm, tilt deg). Set `task.held_asset_pos_noise` to zero
  with it, as `TactilePose` does.
