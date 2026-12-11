So, how do we actually use tactile sensors in Isaac Lab via TacEx?

In general you need to
- use a robot asset with the sensor models
- define your sensor config
    - here you can use preconfigured configs (see `source/tacex_assets/tacex_assets/sensors/gelsight_mini` directory) or
    - define everything yourself (i.e. what sort of optical/marker simulation, what the resolution should be etc -> [see other Tutorial]).

>[!NOTE]
> Depending on the tactile simulation you have different limitations.
> For more details see [Reference Table].
> The GPU based taxim approach with phyx rigid bodies works with Isaac Lab and can be used for direct and manager based workflow.
> The UIPC simulation currently only works with a direct workflow and requires the use of `UipcRLEnv` (instead of the default `DirectRLEnv`).

In the following examples that show how we add GelSight sensors existing  environments of Isaac Lab.

The full envs can be found in `tacex/source/tacex_tasks/tacex_tasks`.

# Direct Workflow

The Direct workflow allows for more flexibility in the implementation details.
Right now, the UIPC simulation is only implemented for the direct workflow.

This example showcases how existing `Factory` environments from Isaac Lab can be adjusted to include GelSight sensors.
The full env can be found in `source/tacex_tasks/tacex_tasks/factory`.
Here is quick rundown for how the environments can be created:
- copy the factory task folder from `IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/factory` into `tacex/source/tacex_tasks/tacex_tasks`
- adjust the `factory_env_cfg.py`:
  - add an import: `from tacex_assets import TACEX_ASSETS_DATA_DIR`
  - change the spawn config of the robot to use our robot with GelSight Mini's: `usd_path=f"{TACEX_ASSETS_DATA_DIR}/Robots/Franka/GelSight_Mini/Gripper/physx_rigid_gelpads.usd",`
  - add configs for the tactile sensors:
```python
gsmini_left = GelSightMiniCfg(
    prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_left",
    sensor_camera_cfg=GelSightMiniCfg.SensorCameraCfg(
        prim_path_appendix="/Camera",
        update_period=0,
        resolution=(32, 32),
    ),
    device="cuda",
    debug_vis=True,  # for rendering sensor output in the gui
    # update Taxim cfg
    marker_motion_sim_cfg=None,
    data_types=["tactile_rgb"],  # marker_motion
)
# settings for optical sim
gsmini_left.optical_sim_cfg = gsmini_left.optical_sim_cfg.replace(
    with_shadow=False,
    device="cuda",
    tactile_img_res=(32, 32),
)
gsmini_right = gsmini_left.replace(
    prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_right",
)
```

- register the env's by adjusting `__init__.py`:
  - id=`TacEx-Factory-PegInsert-Direct-v0`,
  - entry_point=`f"{__name__}.factory_env:FactoryEnv"`


- spawn the sensors by adding this to `_setup_scene()` method of `factory_env.py`
```python
# sensors
self.gsmini_left = GelSightSensor(self.cfg.gsmini_left)
self.scene.sensors["gsmini_left"] = self.gsmini_left

self.gsmini_right = GelSightSensor(self.cfg.gsmini_right)
self.scene.sensors["gsmini_right"] = self.gsmini_right
```

You can train the environments via:
> Call from source dir of the TacEx repo

- `isaaclab -p ./scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-PegInsert-Direct-v0 --num_envs 206 --enable_cameras`
- `isaaclab -p ./scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-GearMesh-Direct-v0 --num_envs 206 --enable_cameras`
- `isaaclab -p ./scripts/reinforcement_learning/rl_games/train.py --task TacEx-Factory-NutThread-Direct-v0 --num_envs 206 --enable_cameras`

# Sensor Orientation and Resolution

<img src="../_static/tutorials/gsmini_frame.png" alt="GelSight Mini sensor asset with the axes of its case frame" width="350" height="auto">
<img src="../_static/tutorials/gsmini_orientation.png" alt="GelSight Mini image axes, gelpad axes and default sizes" width="500" height="auto">

For the GelSight Mini presets and the Franka single adapter asset:

- **The tactile image axes are the axes of the sensor case frame:** image right is +x, image down is +y, and +z points
  out of the gel towards the object. The camera sits at the base of the case, in the origin of this frame, and looks
  along +z through the gel (first figure).
- **The gelpad body frame is the case frame turned by 180° about z.** In it, image right is -x and image down is -y.
  This matters for everything defined in the gelpad frame: the gelpad mesh, and for TacSL the tactile points
  (`tactile_array_size`) and `contact_normal_local`.
- On the real sensor, image bottom is the side with the USB port and image left is the side with the logo.
- This is the same convention as the real-sensor software:
  - [gs_sdk](https://github.com/joehjhuang/gs_sdk#coordinate-conventions) documents X = image right, Y = image down,
    Z = out of the gel, i.e. our case frame.
  - Checked on hardware: the real GelSight Mini images, read through [gsrobotics](https://github.com/DH-Ng/gsrobotics) and shown in the sim scene with
    `TacEx-Sim2Real/scripts/show_real_gsmini.py`, match the orientation of our simulated sensor (contact position and the
    USB/logo sides agree).
- The image is seen from the camera behind the gel. Looking at the gel from outside mirrors it left to right.
- Resolutions in cfgs are `(width, height)`, tensors are `(height, width, ...)`.
- The image center is not the gelpad origin: it is at about x = -0.5 mm, y = +0.7 mm in the gelpad frame.

The dots in the image are the 63 markers of one real sensor, detected in an image without contact. They are numbered
row by row from the top left. The positions are not a default of the simulation, to use them set:

```python
from tacex_assets import TACEX_SENSORS_DATA_DIR

sensor_cfg.marker_cfg.positions = f"{TACEX_SENSORS_DATA_DIR}/GelSight_Mini/calibs/markers/markers_7x9_320x240.json"
sensor_cfg.marker_cfg.grid = (7, 9)  # optional (rows, columns) check
```

Each gel sits a little differently: for your own sensor see [Calibrating the marker sensor](calibrating_marker_sensor.md).

| Setting / output | Default | Meaning |
|---|---|---|
| `sensor_camera_cfg.resolution` | `(320, 240)` | camera width, height in px. The `GelSightSensorCfg` base class uses `(32, 24)` |
| `tactile_img_res` (optical sim) | `(320, 240)` | width, height of `tactile_rgb`, tensor `(240, 320, 3)` |
| `sensor_camera_cfg.mm_per_pixel`, `reference_img_res` | `0.0634`, `(320, 240)` | viewed area: 20.29 mm wide x 15.22 mm high |
| `force_field.tactile_array_size` (TacSL) | `(25, 20)` | points along gelpad x (image width) and y (image height) |
| `force_field` | `(500, ...)` | point `row * 20 + col`; rows go along +x (image left), cols along +y (image up) |
| `force_field_image` (without markers) | `(320, 400, 3)` | laid out like the camera image, `vis_cell_size = 16` px per point |

# Domain Randomization

The sensor has two augmentation configs. Pick the one that matches what differs on your real sensor:

| What varies | Setting | `marker_motion_image` | `marker_motion` | `tactile_rgb` |
|---|---|---|---|---|
| **Gel:** where the markers are printed or the gel is mounted | `marker_cfg.augmentation`: `offset_x_px`, `offset_y_px`, `rotation_deg`, `position_noise_std_px` | dots move | positions move | - |
| **Camera pose and zoom** | `tactile_image_augmentation`: `shift_x_px`, `shift_y_px`, `rotation_deg`, `scale` | whole picture moves | positions move | whole picture moves |
| **Camera image quality and lighting** | `tactile_image_augmentation`: colors, `blur_sigma_px`, `noise_std` | pixels change | - | pixels change |
| **Marker tracker errors** | `marker_cfg.augmentation`: `jitter_std_px`, `dropout_prob`, `outlier_prob` | - | positions change | - |

`marker_motion` is not computed from the images. Blur or noise in an image therefore does not make the marker
positions less accurate: add tracker errors for that.

## What to randomize for training

It depends on what the policy observes:

| Observation | Randomize | Reason |
|---|---|---|
| Images (`tactile_rgb`, `marker_motion_image`) | gel and camera | A real camera image shows where the dots are, there is no tracker which could fail. |
| Marker positions or flow (`marker_motion`) | gel, camera and tracker errors | A real tracker adds these errors. |

To choose the upper limit of `jitter_std_px`, record your real sensor without contact and take the standard deviation of
the tracked marker positions.

Tracker errors do not move the dots of the gel. `sensor.marker_positions` (num_envs, M, 2) gives where the dots are, and
`marker_motion[:, 1]` where the tracker sees them. The marker debug window shows both: the dots at `marker_positions`
and the arrows from `marker_motion`. A dropped marker therefore keeps its dot but has no arrow.

## Where to set shift and rotation

| `data_types` | Set shift and rotation in | Moves |
|---|---|---|
| includes `tactile_rgb` or `marker_motion_image` | `tactile_image_augmentation` only | images and `marker_motion` |
| only `marker_motion` | `marker_cfg.augmentation` (`offset_x_px`, `offset_y_px`, `rotation_deg`) | `marker_motion` |

What counts is the requested output, not whether an optical simulator is configured.

A shifted gel and a shifted camera change `marker_motion` in the same way, they only differ in the images. The sensor
therefore raises a `RuntimeError` if both configs set the same movement. The other marker settings (position noise,
jitter, dropout, false detections) can always be combined with `tactile_image_augmentation`.

## Example: camera shift in the images and the marker motion

To shift and rotate `tactile_rgb`, `marker_motion_image` and `marker_motion` together, set the movement **only** in
`tactile_image_augmentation`:

```python
from tacex import GelMarkerCfg, GelSightSensorCfg

# cfg: a GelSightSensorCfg with optical and marker motion simulation
cfg.data_types = ["tactile_rgb", "marker_motion", "marker_motion_image"]

# camera: moves the images and the marker positions by the same amount
cfg.tactile_image_augmentation = GelSightSensorCfg.TactileImageAugmentationCfg(
    shift_x_px=(-4.0, 4.0),
    shift_y_px=(-4.0, 4.0),
    rotation_deg=(-2.0, 2.0),
)

# optional, individual markers and tracking: no offset_x_px, offset_y_px or rotation_deg here
cfg.marker_cfg.augmentation = GelMarkerCfg.MarkerAugmentationCfg(
    position_noise_std_px=(0.0, 1.0),
    jitter_std_px=(0.0, 0.5),
    dropout_prob=(0.0, 0.02),
)
```

Each env draws its shift and rotation at reset and keeps them for the episode. The shift is given in pixels of the
images and is rescaled if the marker positions refer to another resolution. `height_map` and the contact outputs are not
moved.
