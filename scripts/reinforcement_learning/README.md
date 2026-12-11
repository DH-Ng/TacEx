# Reinforcement Learning Scripts

`train.py` and `play.py` run Isaac Lab's unified RL entrypoints with the TacEx tasks registered. Pick the library with
`--rl_library` (`rsl_rl`, `skrl` or `rl_games`):

```bash
# from the TacEx root directory
python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 2048 --viz none
python scripts/reinforcement_learning/play.py --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 16 --viz kit
```

List all TacEx environments with:

```bash
python scripts/reinforcement_learning/list_envs.py
```
