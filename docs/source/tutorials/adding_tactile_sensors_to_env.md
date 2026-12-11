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
        sensor_camera_cfg = GelSightMiniCfg.SensorCameraCfg(
            prim_path_appendix = "/Camera",
            update_period= 0,
            resolution = (32,32),
        ),
        device = "cuda",
        debug_vis=True, # for rendering sensor output in the gui
        # update Taxim cfg
        marker_motion_sim_cfg=None,
        data_types=["tactile_rgb"], #marker_motion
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
