# Surface reconstruction from simulated tactile images

Trains a per pixel network that maps tactile RGB + pixel position to surface gradients, purely on data from the
GelSight Mini Taxim simulation. Follows the calibration pipeline of `gs_sdk`, but the labels come from the known
ball pose instead of manual annotation.

Run from the repository root with the Isaac Lab python environment.

```bash
# 1. collect + annotate ball indentations
python scripts/surface_reconstruction/collect_data.py --headless --num_envs 16 --num_samples 800
# 2. train (no Isaac Sim needed)
python scripts/surface_reconstruction/train_model.py
# 3. sim mesh vs. reconstructed mesh on spheres and test shapes
python scripts/surface_reconstruction/evaluate_model.py --headless --num_envs 16 --samples_per_shape 16 --debug_vis
```

Outputs go to `outputs/surface_reconstruction/{dataset,model,evaluation}` (`--help` lists all options).
`collect_data.py` refuses to replace an existing dataset without `--overwrite`.

The network, its input features, the calibration procedure and data format follow
[GelSight SDK (gs_sdk)](https://github.com/joehjhuang/gs_sdk) by Hung-Jui Huang and Ruihan Gao (GPL-3.0). Trained
models run on the real sensor with `Reconstruction3D` of
[gsrobotics](https://github.com/DH-Ng/gsrobotics).

**License:** unlike the rest of TacEx (MIT), the scripts in this folder are distributed under the GNU General Public
License v3.0 (see [LICENSE](LICENSE)). This does not change the license of the TacEx packages they use.

## Data

- `dataset/raw/`: tactile images, camera height maps, background, gel map, `catalog.csv` (ball pose), `meta.json`.
- `dataset/annotated/`: per sample contact center/radius, contact and label masks, gradient angles, previews, split.

Labels are computed analytically (perspective correct) from the sphere pose. Only pixels where Taxim's gel lies
exactly on the ball are labeled (deeper than `contact_scale` x pressing depth, minus `--mask_erosion_px`): Taxim
shades a smoothed gel around that region, where the ball's normals would not match the image.

## Labeling the whole contact

With the calibrated `contact_scale` (0.4) the outer ring of a contact is smoothed and not labeled. Pass
`--contact_scale 0` to `collect_data.py` **and** `evaluate_model.py` to let the gel lie on the object over the whole
contact, as the manual calibration of `gs_sdk` assumes; the whole contact circle (minus `--mask_erosion_px`) is then
labeled. This changes the rendered images, so train and evaluate with the same value unless you compare on purpose.

## Comparing models (e.g. sim vs. real trained)

```bash
python scripts/surface_reconstruction/compare_models.py \
    --models sim=outputs/surface_reconstruction/model/nnmodel.pth real=CALIB_DIR/model/nnmodel.pth \
    --datasets CALIB_DIR outputs/surface_reconstruction/dataset
```

`--datasets` takes real calibration folders (see below) and datasets of
`collect_data.py`. Every model gets the same background correction and integration and is scored on the whole contact
circle (minus `--margin_px`), split into `inner` and `ring`. By default only the test/validation split is used; for a
fair test of a real trained model that split has to be the one it was not trained on. `--images a.png b.png
--background bg.png` additionally plots images without ground truth.

`outside MAE` is the height error around the contact and `footprint` the area deeper than 0.05 mm relative to the
object's (above 1: widened).

For real images the ground truth is the ball cap above the labeled circle (height 0 on the circle). The real gel also
sinks around the contact, so compare `aligned_rmse_mm`, normals and `depth_ratio` rather than absolute heights.

## Calibrating a real sensor

```bash
# 1. collect and annotate ball presses (repeat with a second, smaller ball and the same --calib_dir)
python scripts/surface_reconstruction/calibrate_real_sensor.py \
    --calib_dir CALIB_DIR --ball_diameter 6.0 --mm_per_pixel MEASURED_VALUE --auto_save
# 2. train
python scripts/surface_reconstruction/train_model.py --dataset_dir CALIB_DIR --model_dir CALIB_DIR/model
# 3. score on the held out presses
python scripts/surface_reconstruction/compare_models.py \
    --models real=CALIB_DIR/model/nnmodel.pth sim=outputs/surface_reconstruction/model/nnmodel.pth \
    --datasets CALIB_DIR
```

Collection needs the sensor and the `gelsight` package ([gsrobotics](https://github.com/DH-Ng/gsrobotics),
`pip install -e .`), no Isaac Sim. Images are cropped and resized as by `gelsight`'s `GelSightMini` (`--config_path`
for a config other than its defaults); measure `mm_per_pixel` on such images. The network takes BGR images, while
`GelSightMini` returns RGB.

Take the background without touching the gel, then press the ball by hand into the dashed circle until its radius
matches. The detected contact circle (solid) is the label, so a press does not have to hit the target exactly: SPACE
saves any detected contact. Check that the solid circle lies on the contact edge and correct it with `+`/`-` if needed
(see also `preview.png` of each sample).

The detector was only tested on simulated images (where the gel lies on the ball over the whole contact: center within
0.5 px, radius about 1.5 px too small); its accuracy on a real sensor still has to be checked.
`--replay_dir DIR` (with `background.png` and images) tries the script without a sensor.

## Contact area

A reconstruction shows the gel, including its slopes around the object. `common.contact_mask` (also
`Reconstructor.contact`) estimates where the object touches: surface curved like a bowl and deformed by more than
0.15 mm. Use the heights inside this mask and treat the rest as unknown. In simulation (spheres and test shapes,
full contact Taxim, model of the full contact data) it reached an IoU of 0.71 with an area 1.1 times the true one,
against 0.27 and 2.8 times for all pixels differing from the background, and 0.65 for a relative depth threshold.
Shallower contacts, flat faces and concave parts can be missed, and it has not been tested on a real sensor.

To get these estimates as sensor outputs in simulation (`contact_depth`, `contact_mask`), set
`ContactSimulatorCfg(surface_model_path=...)` and request `tactile_rgb` too. It runs gsrobotics' `Reconstruction3D`, so
only per pixel (`mlp`) models work.

## Real to sim

`real_to_sim.py` puts the object seen in a real image into Taxim (no Isaac Sim) and compares deformed gel, image and
reconstruction with the real ones, inside the contact and around it. Several `--contact_scale` and `--sigma_scale`
values search Taxim's deformation parameters.

```bash
# ball presses: the shape is known
python scripts/surface_reconstruction/real_to_sim.py --calib_dir CALIB_DIR --shape ball \
    --real_model CALIB_DIR/model/nnmodel.pth --contact_scale 0 0.2 0.4 --sigma_scale 0.5 1 1.5 2
# any object: shape from the real reconstruction inside the contact mask
python scripts/surface_reconstruction/real_to_sim.py --images a.png --background bg.png --mm_per_pixel 0.0634 \
    --real_model CALIB_DIR/model/nnmodel.pth --sim_model outputs/surface_reconstruction/model_full/nnmodel.pth
```

Inside the contact, the gel comparison of `--shape reconstruction` agrees by construction. The image comparison also
contains the color calibration of Taxim vs. your sensor.

## Pixel size and deformation model

Taxim shades slopes, so it needs the size of a pixel on the gel. `TaximSimulator` takes it from the sensor camera
(`sensor_camera_cfg.mm_per_pixel`, 0.0634 mm at 320 px for the GelSight Mini) instead of the calibration's `pixmm`
(0.059 mm); the gel map keeps its height (`gelmap_pixmm`). An explicit `pixmm` in `taxim_parameters` wins. Datasets
and models created before this change are outdated (slopes were rendered about 7 % too steep).

`--deform_model sheet` (`collect_data.py`, `evaluate_model.py`, `real_to_sim.py`; Taxim parameter `deform_model`) is an
experimental alternative to Taxim's Gaussian blurs: a stretched sheet resting on the object
(`gpu_taxim/sim/stretched_sheet.py`). `--sheet_length_mm` sets how far the deformation reaches around a contact,
`--sheet_bending_mm` the bending stiffness; where the gel touches follows from the solution, so `contact_scale` has no
effect, and `collect_data.py` labels only those pixels. With the default 25 solver iterations Taxim takes about 1.8
times as long as with the blurs (16 and 64 envs, `benchmark_taxim_deformation.py`). On two
real example images, with a real model of unverified accuracy, a sheet matched the gel around the contact slightly
better than the best Gaussian setting (0.07 vs. 0.08 mm) and the image about equally; fit the parameters on your own
presses.

## Training through the solver

`train_through_solver.py` refines a model of `train_model.py` on the error of the integrated surface instead of the
per pixel gradients:

```bash
python scripts/surface_reconstruction/train_through_solver.py --dataset_dir CALIB_DIR \
    --init_model CALIB_DIR/model/nnmodel.pth --model_dir CALIB_DIR/model_solver
python scripts/surface_reconstruction/compare_models.py \
    --models base=CALIB_DIR/model/nnmodel.pth solver=CALIB_DIR/model_solver/nnmodel.pth --datasets CALIB_DIR
```

With `--outside zero` (default) the target is the object on an untouched gel: the ball cap inside the contact circle,
0 outside. `--architecture context` (default) adds convolutions that see the surrounding pixels, which is needed to
tell the object from the deformed gel around it; `mlp` keeps the per pixel network and the `gs_sdk` file format.
`context` models run in these scripts, not in `gsrobotics`. `--outside no_rim` only forbids heights above the untouched
gel outside the contact. **Training data are balls only, and it shows** (sim, full contact): on unseen balls the `context` model reduces the
height error from 0.077 to 0.013 mm, but on the 22 test shapes of `evaluate_model.py` it is worse than the starting
model (normals 4.1° vs 2.4°), and `mlp` with `--outside zero` is much worse (7.5°). Use these models for ball like
contacts only, unless the training data covers other shapes; `no_rim` has not been evaluated.


`--gel_shape calib|flat|dome|cylinder_x|cylinder_y|tilt|wave|<gelmap.npy>` and `--gel_amplitude_mm` work for
collection and evaluation. The network predicts the gradients of the whole gel surface, and Taxim's color model does
not depend on the gel map, so a model can be evaluated on another gel shape than it was trained on. To train on
several shapes, pass several datasets: `train_model.py --dataset_dir <a> <b>`.

Reconstruction assumes the undeformed (rest) gel surface is known: it fixes the integration offset.

Where the image looks like the no-contact image, `evaluate_model.py` and `compare_models.py` integrate the rest gel's
gradients instead of the predicted ones, which reduces drift far from the contact on real images (`--bg_threshold`,
default 8 of 255). It also removes the gentle slopes of the gel around a contact, which slightly raises the absolute
height error on sim data; compare with `--no_bg_mask`.
Taxim renders an undeformed gel exactly like the background; datasets and models created before that change are
outdated and have to be collected and trained again.

On strongly curved gels Taxim only lets the gel conform to indentations close to the highest point of the gel, so
shallow contacts far from it are rejected during collection.

## Metrics (`evaluation/metrics.json`, `metrics.csv`)

| metric | meaning |
|---|---|
| `object_*` | reconstruction vs. sim mesh inside the contact area (object below the undeformed gel) |
| `object_aligned_rmse_mm` | same after removing the mean offset (shape error only) |
| `conforming_*` | vs. sim mesh where the gel lies on the object |
| `ring_*` | vs. sim mesh in the outer ring of the contact (see `--ring_fraction`) |
| `gel_*` | vs. the deformed gel Taxim renders, i.e. the network + integration error alone |
| `contact_iou` | predicted (`common.contact_mask`) vs. true contact area |

An RGB image only shows the deformed gel. Sharp edges, steep tips and gaps between features are smoothed by the gel,
so `object_*` errors there are a property of the sensor (simulation), not of the network.

With `--debug_vis`, `evaluation/debug/` contains figures (images, height and error maps, cross sections, 3D surfaces)
and PLY meshes of both surfaces. Without `--headless`, point clouds of the sim (green) and reconstructed (red)
surface are also shown beside each sensor in the viewport (height x3).
