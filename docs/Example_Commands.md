# Example Commands
Some example commands for training etc.

Run all commands from the TacEx root directory with `uv run --extra isaacsim python ...` (see [Local-Installation](source/installation/Local-Installation.md)).
Alternatively, activate the environment once with `source .venv/bin/activate` and use plain `python`.
`--headless` no longer exists in Isaac Lab 3.0: use `--viz none` (no window) or `--viz kit` (Kit GUI).

To list all TacEx environments:
```bash
# Assuming you are in the TacEx root directory
uv run --extra isaacsim python scripts/reinforcement_learning/list_envs.py
```

## Training

```bash
uv run --extra isaacsim python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 2048 --viz none
```

## Play
```bash
uv run --extra isaacsim python scripts/reinforcement_learning/play.py --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 16 --viz kit
```

## Other
You can activate tensorboard with
```bash
uv run python -m tensorboard.main --logdir logs/rsl_rl/franka_reach_direct
```

You can debug RL training scripts by (for example) running the command
```bash
uv run --extra isaacsim python -m debugpy --listen 3000 --wait-for-client _your_command_
```
and then attaching via VScode debugger.
