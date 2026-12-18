# Reinforcement Learning Scripts

The TacEx tasks are registered through the `isaaclab.tasks` entry point of `tacex_tasks`, so Isaac Lab's own CLI
trains and plays them. Pick the library with `--rl_library` (`rsl_rl`, `skrl` or `rl_games`):

```bash
# from the TacEx root directory
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 2048 --viz none
uv run --extra isaacsim isaaclab play --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 16 --viz kit
```

`skrl` and `rl_games` need their extras (`uv sync --extra isaacsim --extra skrl --extra rl-games`). `rl_games` needs
`--num_envs` to be a multiple of 1024 for the reach task.

The reach task can also run on Newton, which does not need Kit/PhysX (`uv sync` without `--extra isaacsim`):

```bash
uv run isaaclab train --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 2048 --viz none physics=newton_mjwarp
```

List all TacEx environments with:

```bash
uv run --extra isaacsim python scripts/reinforcement_learning/list_envs.py
```
