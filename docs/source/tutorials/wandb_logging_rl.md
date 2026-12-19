# Logging RL runs to Weights & Biases

Examples use `TacEx-Assembly-PegInsert-Franka-v0` with RSL-RL.  
You can find the files in `source/tacex_tasks/tacex_tasks assembly`.  
Run all commands from the repository root.

## Run a task with wandb

Log in once (the API key is on <https://wandb.ai/authorize>):

```bash
uv run --with wandb==0.26.1 wandb login
```

Train:

```bash
uv run --with wandb==0.26.1 isaaclab train --rl_library rsl_rl --task TacEx-Assembly-PegInsert-Franka-v0 \
    --viz none physics=newton_mjwarp \
    --logger wandb --log_project_name tacex_insertion \
    --run_name "baseline_$(git rev-parse --short HEAD)" \
    agent.save_interval=100
```

- **Pin `wandb==0.26.1`** (the version in Isaac Lab's lockfile). The newest release crashes at startup
  (`wandb.util` has no `generate_id`). `wandb` is not a dependency of TacEx, `--with` adds it for this command only.
  An Isaac Lab which takes `generate_id` from `wandb.sdk.lib.runid` works with the newest release as well.
- **Team account:** set `WANDB_ENTITY=<team>`.
- **No network:** set `WANDB_MODE=offline` and upload later with `wandb sync wandb/offline-run-*`.
- **PhysX:** in the `uv` environment, Isaac Sim currently fails to load its USD libraries, with or without wandb.
  Use `physics=newton_mjwarp`.

Resume or play a run from wandb, using the reference printed at the start of training (you get `<entity>/tacex_insertion/<run_id>` by copying `run path` of a run in the Wandb browser ui):

```bash
uv run --with wandb==0.26.1 isaaclab play --rl_library rsl_rl --task TacEx-Assembly-PegInsert-Franka-v0 \
    physics=newton_mjwarp --viz newton_gl --checkpoint wandb:<entity>/tacex_insertion/<run_id>
```
This continues the training run from the last iteration, but creates a new wandb run.

To continue the wandb run:
```bash
WANDB_RUN_ID=<run_id> WANDB_RESUME=must \
uv run --with wandb==0.26.1 isaaclab play --rl_library rsl_rl --task TacEx-Assembly-PegInsert-Franka-v0 \
    physics=newton_mjwarp --viz newton_gl --checkpoint wandb:<entity>/tacex_insertion/<run_id>
```

### What gets uploaded

- Metrics, the full env and agent config (including local paths) and system statistics.
- The uncommitted diffs of TacEx and Isaac Lab. Check them for anything private.
- Every checkpoint. One is about 300 MB with the insertion LSTM, so the default `save_interval=25` uploads about
  5 GB over 400 iterations.

### Videos

`--video --video_interval 2000 --video_length 200` uploads clips. It needs `--with moviepy --with imageio-ffmpeg` and a
visualizer. It does not work with `--viz none`. 
With the default Kit visualizer it fails in the `uv` environment (see PhysX above).

> Need to have video packages installed -> `uv pip install "moviepy<2"`

Videos are saved locally (in the logs folder where checkpoints are saved)
and uploaded to wandb.

**Note**:   
The video records the current visualizer view, so don't pause the rendering.

## What to look at

| Metric | Meaning | Use it to |
|---|---|---|
| `Curriculum/success_rate`, `engaged_rate` | Share of ending episodes that are inserted / engaged | **Judge and compare runs** |
| `Episode_Reward/<term>` | Episode sum of the weighted term divided by the episode length in seconds | Find which term the policy lives from |
| `Episode_Termination/<term>` | How episodes end | Spot exploits and instabilities |
| `Train/mean_reward`, `mean_episode_length` | Totals | Check that learning happens |
| `Policy/mean_std` | Exploration noise | Should fall slowly |
| `Loss/value`, `Loss/surrogate`, `Loss/learning_rate` | PPO health | Debug |
| `Perf/total_fps` | Speed | Catch slowdowns |

- The assembly Task uses a weight of 25 (``_W=25``), therefore `Episode_Reward/success` / 25 is the share of the episode spent inserted.
- `abnormal`, `oob` and `wrist_limit` terminations should stay near 0.
- Reward is not comparable between runs with different reward terms or weights. Success rate is.
- The x-axis is the PPO iteration. Env steps are `iteration * num_steps_per_env * num_envs`.

## Log your own metrics

A curriculum term may return a number or a dict, which is logged under `Curriculum/<term name>`. It does not have to
change anything. In `assembly/grasped_env_cfg.py`:

```python
def final_errors(env, env_ids):
    context = env.termination_manager.get_term_cfg("progress_context").func
    if env.common_step_counter == 0:
        return {"xy_mm": 0.0, "depth_mm": 0.0}
    return {
        "xy_mm": 1000.0 * context.xy_distance[env_ids].median().item(),
        "depth_mm": 1000.0 * context.z_distance[env_ids].median().item(),
    }


# in GraspedCurriculumCfg
final = CurrTerm(func=final_errors)
```

These show how close a policy gets while `success_rate` is still 0. Useful additions for insertion: peg tilt, contact
force on the peg, action magnitude, share of dropped pegs.

## Workflow for designing and testing an env

1. **Without learning.** `uv run isaaclab zero_agent` and `random_agent` with `--task ... physics=newton_mjwarp
   --viz newton_gl`: do resets look right, does anything explode or interpenetrate?
2. **Smoke run, no wandb.** `--num_envs 64 --max_iterations 3`: does it run, are all metrics there?
3. **Easy version first.** Shrink the reset ranges or widen the hole. If PPO cannot solve that, the problem is the
   observations, actions or reward, not the difficulty.
4. **Real runs with wandb.** Change one thing per run and override it on the command line, so it shows up as a config
   column:

   ```bash
   WANDB_RUN_GROUP=ema_sweep WANDB_NOTES="less action smoothing, expect faster engage" \
   uv run --with wandb==0.26.1 isaaclab train ... --seed 1 env.actions.arm_action.ema_factor=0.25
   ```

5. **Confirm with at least 3 seeds** (`--seed`) before believing a difference.
6. **Play the checkpoint and watch it.** A good curve can hide an exploit.

Keep runs comparable:

- **Commit before a run** and put the hash in `--run_name`.
- Use `WANDB_RUN_GROUP` for one experiment (group by it in the UI to average seeds) and `WANDB_NOTES` for the
  hypothesis.
- Start a new project when the task changes so much that old curves are meaningless, for example after swapping the
  parts.
- In the workspace, pin `success_rate`, `engaged_rate` and the termination panels, and show `env_cfg` / `train_cfg`
  values you vary as table columns.
