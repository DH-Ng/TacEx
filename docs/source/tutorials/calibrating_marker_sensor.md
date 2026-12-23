# Calibrating a marker gel sensor (sim ↔ real)

Goal: the simulated and the real GelSight Mini produce the same marker observation, `(markers, 3)`:
shear right and shear down in the camera image, and a normal part in `[0, 1]`.

| | Source |
|---|---|
| Sim | TacSL output `marker_force`: contact forces averaged around each marker |
| Real | `gelsight.utilities.force_field.marker_force`: marker displacement and indentation depth |

A real sensor measures no forces, so the two sides only agree after calibrating the scales below.

You need the [gsrobotics](https://github.com/DH-Ng/gsrobotics) package (`gelsight`, with `force_field.py`) in the
Python environment of the real sensor. Run the TacEx commands from the repository root with the Isaac Lab Python.

## 1. Fix the image pipeline

Use the same image everywhere: 320x240, cropped like `GelSightMini` (`border_fraction=0.15`). Do all steps below with
the same camera settings.

Measure `mm_per_pixel` on such an image (press a ruler or an object of known size onto the gel, divide the length in mm
by the length in pixels). Set it in `sensor_camera_cfg.mm_per_pixel` and pass it to `marker_force` and
`Reconstruction3D`. The default is 0.0634.

## 2. Marker positions

Save an image **without contact**:

```python
import cv2
from gelsight.gelsightmini import GelSightMini

cam = GelSightMini(target_width=320, target_height=240)
cam.select_device(0)
cam.start()
frame = None
while frame is None:
    frame = cam.update(0)  # RGB
cv2.imwrite("markers.png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
```

Detect the markers:

```bash
python scripts/tools/detect_marker_positions.py markers.png --rows 7 --cols 9
```

Open the written preview image: every marker needs one cross, numbered row by row from the top left. If the count is
wrong, adjust `--darkness` (default 0.75; higher also accepts lighter pixels).

Give the JSON file to the simulated sensor:

```python
sensor_cfg.marker_cfg.positions = "/path/to/markers_positions.json"
sensor_cfg.marker_cfg.grid = (7, 9)  # optional (rows, columns) check
```

You can also give the image (`markers.png`) instead of the JSON file, then the markers are detected when the sensor is
created. Set `grid` in that case, so that a missed or extra marker raises an error.

If you use the `marker_motion_image` output and give the image, the size, edge blur and color of the dots are fitted to
it too. Set `sensor_cfg.marker_cfg.fit_image = False` to keep your own values. With a JSON file, fit them with:

```python
sensor_cfg.marker_cfg.fit_appearance("markers.png")
```

(or print the values with `detect_marker_positions.py markers.png --fit`). Compare the simulated image with the real one
afterwards. Speckle, fringes and the contact effects are not fitted.

Redo this step after changing the gel or remounting it.

## 3. Check the alignment

Run the simulation with `data_types` containing `"marker_force"` and `"force_field_image"` (TacSL also needs
`force_field.elastomer_prim_path_expr` and `contact_object_prim_path_expr`, see
`scripts/demos/tactile_sim_approaches/envs/sensor_configs.py`).

- Touch the gel near **one corner**, on the real sensor and in simulation (same place on the gel). The same markers
  must react. If the sim reacts elsewhere (mirrored or rotated), check the camera pose and
  `force_field.contact_normal_local` before calibrating anything.
- Look for the warning `markers have no tactile point within marker_pool_radius_mm`. These markers always read zero in
  simulation. Change `force_field.tactile_array_size` (rows follow the first, cols the second in-plane axis of the gel
  body), reduce `tactile_margin`, or increase `marker_pool_radius_mm` until the warning is gone.

If you change `marker_pool_radius_mm`, pass the same value as `pool_radius_mm` on the real side.

## 4. Depth on the marker gel (normal channel)

Skip this if your observation does not use the normal channel.

Check the current model with a ball of known radius `R`. Press it in, measure the radius `a` of the contact circle in
mm, and compare the deepest reconstructed point with `R - sqrt(R² - a²)`. The real gel also sinks around the contact,
so compare the depth relative to the contact edge.

```python
from gelsight.utilities.reconstruction import Reconstruction3D

reconstruction = Reconstruction3D(320, 240, net_path="models/nnmini.pth", mm_per_pixel=0.0634, marker_gel=True)
# do not touch the gel until reconstruction.ready
depth_mm = reconstruction.get_depthmap(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))[0]  # indentations are negative
```

Check `reconstruction.marker_mask`: it must cover all markers and little else.

If the depth is wrong, train a model for your sensor with `scripts/surface_reconstruction` (see its README). The
training scripts do not know about markers, so fill them in a copy of the collected data first:

```bash
python scripts/surface_reconstruction/calibrate_real_sensor.py \
    --calib_dir CALIB_DIR --ball_diameter 6.0 --mm_per_pixel 0.0634
```

```python
# fill_markers_in_dataset.py (needs gelsight and torch)
import shutil
from pathlib import Path

import cv2
import torch

from gelsight.utilities.reconstruction import fill_markers, find_markers

source, target = Path("CALIB_DIR"), Path("CALIB_DIR_filled")
shutil.copytree(source, target)
for path in [target / "background.png", *target.rglob("gelsight.png")]:
    image = torch.from_numpy(cv2.imread(str(path))).float()
    filled = fill_markers(image, find_markers(image))
    cv2.imwrite(str(path), filled.round().clamp(0, 255).byte().numpy())
```

```bash
python scripts/surface_reconstruction/train_model.py --dataset_dir CALIB_DIR_filled --model_dir CALIB_DIR_filled/model
```

Use `CALIB_DIR_filled/model/nnmodel.pth` as `net_path`. The contact circle detection of the collection script has not
been tested with markers: check `preview.png` of every sample and correct the radius with `+`/`-` while collecting.

## 5. Choose the real scales

Fix the real side once, then fit the simulation to it.

| Real argument of `marker_force` | Meaning | Choose |
|---|---|---|
| `shear_mm_scale` | displacement giving a shear of 1 | 0.5 (default) |
| `depth_max_mm` | depth giving a normal part of 1 | your largest expected indentation |

Start the simulation with matching values:
`marker_normal_force_max = normal_contact_stiffness * depth_max_mm / 1000` (default stiffness 1.0) and
`marker_shear_force_scale = 0.0005`.

## 6. Record matching data

Move the same indenter along the same trajectory on both sides, with a robot or a linear stage. Record:

1. **Presses** without lateral motion, at several positions and depths.
2. **Slides** at constant speed and depth, in several directions.

Real side:

```python
import json

import cv2
import numpy as np

from gelsight.marker_tracker import MarkerTracker
from gelsight.utilities.force_field import marker_force

# frame: current RGB image without contact; reconstruction is ready (step 4)
tracker = MarkerTracker(frame)
initial = np.stack([tracker.Ox, tracker.Oy], axis=1)
sim_order = np.array(json.load(open("markers_positions.json"))["positions"])
order = np.linalg.norm(sim_order[:, None] - initial[None], axis=-1).argmin(axis=1)
assert len(set(order)) == len(sim_order), "tracker and marker file do not match: detect the markers again"

DEPTH_MAX_MM = 1.0  # from step 5
recorded = []
while recording:  # your trajectory
    frame = cam.update(0)
    depth_mm = reconstruction.get_depthmap(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))[0]
    current, _ = tracker.track_markers_with_optical_flow(frame.copy())  # draws into its input
    if len(current) != len(initial):
        continue  # lost markers: restart the tracker without contact
    recorded.append(marker_force(initial[order], current[order], depth_mm, depth_max_mm=DEPTH_MAX_MM))
np.save("real_press.npy", np.stack(recorded))  # (T, markers, 3)
```

Leave out `depth_mm` if you do not use the normal channel.

Simulation side, per step:

```python
recorded.append(sensor.data.output["marker_force"][0].cpu().numpy())
```

Both files must contain corresponding frames. The easiest way is to average a short window at the same point of each
motion, giving one sample per press or slide.

## 7. Fit the simulation

**Presses first** (they fix the scales):

```python
import numpy as np

real = np.load("real_press.npy")  # (samples, markers, 3), matched
sim = np.load("sim_press.npy")


def gain(sim_values, real_values):
    """Factor which brings the sim values closest to the real ones (least squares)."""
    return (sim_values * real_values).sum() / (sim_values**2).sum()


shear_gain = gain(sim[..., :2], real[..., :2])
unsaturated = (sim[..., 2] < 1) & (real[..., 2] < 1)
normal_gain = gain(sim[..., 2][unsaturated], real[..., 2][unsaturated])

print("marker_shear_force_scale *=", 1 / shear_gain)
print("marker_normal_force_max *=", 1 / normal_gain)
```

A negative or near zero gain means the data does not match (order, direction or timing): go back to step 3.

Apply the values. TacSL uses **one** simulator for all of its outputs, so set the same cfg object in both slots if you
also use TacSL's optical output:

```python
tacsl = sensor_cfg.force_field_sim_cfg
tacsl = tacsl.replace(
    force_field=tacsl.force_field.replace(marker_shear_force_scale=..., marker_normal_force_max=...)
)
sensor_cfg = sensor_cfg.replace(force_field_sim_cfg=tacsl)
if "tactile_rgb" in sensor_cfg.data_types:  # only if TacSL also renders the images
    sensor_cfg = sensor_cfg.replace(optical_sim_cfg=tacsl)
```

**Then slides** (they fix the friction). The simulated shear is the tilt of the contact surface (fitted above) plus
friction, `min(tangential_stiffness * speed, friction_coefficient * normal_force)`. Keep the fitted scales and adjust
`force_field.tangential_stiffness` until the shear gain of the slides is close to 1. Raise `friction_coefficient` if the
simulated shear stops growing with the stiffness.

## 8. Validate

Record new presses and slides which were not used for fitting, and compare:

```python
print("mean abs error per channel:", np.abs(sim - real).mean(axis=(0, 1)))
```

Draw both with the same function to see where they differ: `marker_force_image` (real) and the `force_field_image`
output (sim).

When training a policy, randomize `marker_shear_force_scale`, `marker_normal_force_max` and the marker observation
(noise, lost markers) around the fitted values.

## Limitations

- **Friction depends on velocity.** Simulated friction vanishes when the motion stops, while real markers stay
  displaced under a held shear load. No scale fixes this. If your task depends on it, compare marker positions instead,
  using the `marker_motion` output of the FOTS or FEM simulators (they use the same `marker_cfg.positions`).
  For FOTS, set `mm_to_pixel` to `1 / mm_per_pixel` (15.8 for the default; the cfg default is 19.58), and calibrate
  `lamb`, `dilate_scale` and `shear_max` (`scripts/calibration/fit.py --backend r` of TacEx-Sim2Real). With
  `contact_object_prim_path_expr`, its shear is by default how far the object surface at the contact slid. With
  `shear_source="object_origin"` it is the translation of the object's origin, as in the FOTS paper: a rolling ball
  shears then.
- **One step per physics step.** Speed dependent values also depend on how the trajectory is simulated: record the
  slides at the speeds your task uses.
- The procedure has not been validated end to end on a real sensor.
