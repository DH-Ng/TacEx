# Showing and hiding the gelpads

The gelpad meshes of the rigid GelSight robot assets are **hidden**. They are only collision shapes there, and they must
not show up in the images of the tactile sensor camera. Hidden meshes are still simulated: collisions are not affected.

## Showing the gelpads

In code, after the robot is spawned (also while the simulation runs):

```python
from tacex_assets import set_gelpad_visibility

set_gelpad_visibility(env.cfg.robot.prim_path, visible=True)
```

With a GelSight sensor, its cfg can do the same when the sensor is initialized, and the sensor can toggle it later:

```python
cfg = GELSIGHT_MINI_TAXIM_CFG.replace(
    gelpad_prim_path="/World/envs/env_.*/Robot/gsmini_gelpad_left",
    gelpad_visible=True,  # None (default): as authored in the asset
)
sensor.set_gelpad_visibility(False)
```

`scripts/demos/pick_up/pick_up_rigid.py` does this and has a "Show Gelpads" checkbox.

In the Isaac Sim UI: click the eye icon of the `mesh` prim below `gsmini_gelpad_left` / `gsmini_gelpad_right` in the Stage
panel (one per environment).

> [!WARNING]
> Shown pads are also seen by the tactile sensor cameras in Isaac Lab 3.*, which then read a full indentation (4 mm) all the time.
> `pick_up_rigid.py` shows the pads by default: untick "Show Gelpads" to get valid tactile images.

## Newton viewer (`--viz newton_gl`)

The Newton viewer does not follow USD: it draws what the Newton model contained when it was built. So
`set_gelpad_visibility`, the sensor's `gelpad_visible` and the eye icon have no effect there.

Envs with a `TacExRobot` get a "Show Gelpads" checkbox in its panel (in "Rendering Options"). The cfg sets its initial
state:

```python
robot = TacExRobotCfg.from_articulation_cfg(..., newton_gelpad_checkbox=False)  # True: ticked, None: no checkbox
```

With a plain `Articulation`, add it after the env is created:

```python
from tacex.utils.newton_gelpad_checkbox import add_newton_gelpad_checkbox

add_newton_gelpad_checkbox(env.sim.visualizers)
```

## Preparing another asset

`scripts/tools/hide_and_flatten_gelpads.py` authors the pads of a USD file as invisible, with a flat matte material
(plain `pxr`, no Isaac Sim needed). Running it twice is safe.

```bash
uv run python scripts/tools/hide_and_flatten_gelpads.py <usd file> --prims /panda/gsmini_gelpad_left /panda/gsmini_gelpad_right
```

Put the file before `--prims`, otherwise the option swallows it.

The uipc assets are not changed, because their code controls the visibility of the gelpad meshes itself.
