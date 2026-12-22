# Checkpoints

Finished models which are committed, so that the code and the model of a commit belong together. Only final `best.pt`
files (a few MB), no training logs or datasets (`logs/` and `data/` are ignored).

Name: `<object>_<sensors>_<modality>.pt`, e.g. `tactile_pose/peg_right_rgb.pt`. A model only fits a task with the same
`env.tactile.sensors` and `env.tactile.modality`.

Use one in RL (from the TacEx root; the cluster clone has it after a `git pull`):

```bash
uv run --no-sync isaaclab train --rl_library rsl_rl --task TacEx-Assembly-PegInsert-Franka-TactilePose-v0 --viz none \
    env.tactile.extractor.checkpoint_path=$PWD/checkpoints/tactile_pose/peg_right_rgb.pt
```

## Models

| file | object | sensors | modality | resolution | data (physics, samples) | keypoint error | commit |
|---|---|---|---|---|---|---|---|
| (none yet) | | | | | | | |

Fill a row for every model: which physics backend the data came from (Newton or PhysX, see `collect_sim.py`), the
number of samples, the error on held-out simulated data and on real data if measured, and the commit of the code.
