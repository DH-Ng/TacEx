# Ray cast depth for GelSight sensors

The depth image of a GelSight sensor camera can be ray cast against the Newton model
(`tacex.raycast_depth`) instead of being rendered. This needs no Kit/RTX and no camera prim, but only works with
Newton physics.

## Enable it

Set `raycast_surface` in the sensor camera config:

```python
from tacex import GelSightSensor
from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG

camera = GELSIGHT_MINI_TAXIM_CFG.sensor_camera_cfg.replace(
    raycast_surface="object",
    clipping_range_m=(0.024, 0.034),
)
sensor_cfg = GELSIGHT_MINI_TAXIM_CFG.replace(
    prim_path="/World/envs/env_.*/Robot/gelsight_mini_case",
    sensor_camera_cfg=camera,
    data_types=["tactile_rgb"],
)
sensor = GelSightSensor(sensor_cfg)
```

`prim_path` must match exactly one Newton body per environment, the body the camera is mounted on.

## Settings (`sensor_camera_cfg`)

| Setting | Meaning |
| --- | --- |
| `raycast_surface` | `"object"`, `"soft_gelpad"`, or `None` to render with a camera |
| `raycast_ignore_expr` | Regex of bodies, shapes and deformables which are not seen. Default `"/Robot/"` |
| `resolution` | Image size (width, height) |
| `clipping_range_m` | Near and far plane [m]. A miss reads as the far plane, which must not be in front of the gel surface |
| `camera_pos_offset`, `camera_rot_offset` | Camera pose in the sensor body (OpenGL convention) |
| `view_width_m`, `view_height_m` | Size of the view at the gel surface [m] |

## Which surface?

- `"object"`: what presses into the gel. Use it for Taxim, with rigid and with soft gelpads. The image is as sharp as
  the indenter's mesh, and Taxim approximates how the gel wraps around it.
- `"soft_gelpad"`: the surface of a simulated gelpad, seen from behind. Its detail is limited by the pad's mesh.
  Use it if the shape of the pad itself matters.

### `"object"` with a simulated soft gelpad

The pad is in front of the indenter and would hide it, so ignore it by its deformable prim path:

```python
camera = camera.replace(raycast_surface="object", raycast_ignore_expr="/Robot/|/pad_")
```

Here the pads are the prims `{ENV_REGEX_NS}/pad_left` and `pad_right`. Other soft objects stay visible.

### `"soft_gelpad"` and the rest shape

Taxim assumes a flat gelpad. If the pad is not flat, e.g. domed, take its current surface as the undeformed one once,
while nothing touches it:

```python
sensor.camera.capture_rest_depth()
```

## Things to know

- Only `depth` is produced. Camera RGB outputs raise an error.
- A body is seen through its visual shapes, and through its colliders if it has none. A run without Kit and viewer
  may not load the visual meshes, which changes the image (see the report `docs/reports/raycast_depth_report.md`).
- Shapes: mesh, convex mesh, box, sphere, ellipsoid, capsule, cylinder and cone. Height fields and Gaussians are not
  seen (a warning is logged), ground planes are skipped.
- Shapes are read once at start: later changes of their scale or local pose are not picked up.

## Examples

```bash
uv run --no-sync python scripts/demos/newton/run_raycast_tactile.py --viz newton_gl      # indenters, rigid pad
uv run --no-sync python scripts/demos/newton/run_raycast_ball_rolling.py --viz newton_gl # ball rolling
uv run --no-sync python scripts/demos/pick_up/pick_up_soft_newton.py --tactile --viz newton_gl  # soft gelpads
uv run --no-sync python scripts/demos/newton/benchmark_raycast_depth.py --scene shapes --viz none
```
