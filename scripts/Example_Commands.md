# Example Commands
Some example commands for training etc.

To list all TacEx environments:
```bash
# Assuming you are in the TacEx root directory
isaaclab -p scripts/reinforcement_learning/list_envs.py
```

## Training

```bash
python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 2048 --viz none
```

## Play
```bash
python scripts/reinforcement_learning/play.py --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 16 --viz kit
```

## Other
You can activate tensorboard with
```bash
python -m tensorboard.main --logdir logs/rsl_rl/franka_reach_direct
```

You can debug RL training scripts by (for example) running the command
```bash
#python -m pip install --upgrade debugpy
lab -p -m debugpy --listen 3000 --wait-for-client _your_command_
```
and then attaching via VScode debugger.
