# Live plot windows for manager-based envs

`tacex.utils.live_plot_windows.LivePlotWindows` shows one floating, per-env plot window for each reward term and action
in the Newton GL viewer. Vertical red lines mark episode ends.

![Newton viewer with live plot windows](../_static/tutorials/live_plot_windows/newton_viewer.png)

## Add them to an env

In the env config, register the term as an interval event with a zero interval, so that it runs after every env step:

```python
from isaaclab.managers import EventTermCfg as EventTerm

from tacex.utils.live_plot_windows import LivePlotWindows


@configclass
class MyEnvCfg(ManagerBasedRLEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.live_plot_windows = EventTerm(
            func=LivePlotWindows, mode="interval", interval_range_s=(0.0, 0.0), params={}
        )
```

Or declare it as a field of the events config class:

```python
@configclass
class EventsCfg:
    live_plot_windows = EventTerm(func=LivePlotWindows, mode="interval", interval_range_s=(0.0, 0.0), params={})
```

`params={"history": 5000}` changes the number of stored steps (default 2000).

## Run

Any run with the Newton viewer shows the windows:

```bash
uv run isaaclab play --rl_library rsl_rl --task <task> --num_envs 16 --viz newton_gl physics=newton_mjwarp
```

Without that viewer (`--viz none`, `--viz kit`) the term does nothing, so it can stay in the config for training.

The "Plot windows" section in the viewer's sidebar selects the env, the number of steps shown, the y-axis range and which
windows are open.

## What gets plotted

| Windows | Source |
|---|---|
| `reward/<term>`, `reward/total (per step)` | the reward manager |
| `action/<i>` | the action manager |
| `offset/height`, `offset/sideways` (mm) | only with a termination term `progress_context` which has `z_distance` and `xy_distance` |

For example, in `TacEx-Assembly-PegInsert-Franka-v0` are the offsets and the reward terms `keypoint_fine`, `engaged` and `success` open by default.  

An env without these terms shows its first six reward terms. 
The reference lines of the offset plots are the heights and tolerance of the peg
insertion task.

## Resets from outside of a step

`env.step` marks episode ends itself. A script which calls `env.reset()` can add the red vertical line onto the plots with:

```python
env.event_manager.get_term_cfg("live_plot_windows").func.mark_reset()
```

## Without changing the env

For example, `scripts/tools/teleop_env.py` adds the windows to any manager-based env it opens. Direct envs are currently not supported.
