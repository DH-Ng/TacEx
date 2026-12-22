# tacex.tactile_pose

Estimates the in-hand pose of a grasped part from tactile images. Used by the tactile tasks of TacEx
(`tacex_tasks.assembly`) and by TacEx-Sim2Real, so that training, simulation and the real robot share one implementation.

The estimate is two keypoints on the part's axis (top and bottom end) in the TCP frame (centre between the gelpads) and a
contact probability. All quaternions are (x, y, z, w), as in Isaac Lab 3.0.

| Module | Content | Needs |
|---|---|---|
| `labels` | part geometries, keypoint labels and errors | torch |
| `preprocess` | difference images | torch |
| `model` | `TactilePoseNet`, checkpoints | torch |
| `dataset` | shards of simulated/real samples, augmentation | torch, torchvision |
| `estimator` | `TactileFeatureExtractor`: applies or trains the model during RL; observed features | Isaac Lab |
| `visualizer` | markers of predicted and true keypoints | a running simulation |

## How the estimator works

**Task.** A part held between the fingers can sit slightly off or tilted in the grasp, and the policy cannot see it.
The estimator reads it from the GelSight Mini images. It returns two keypoints on the part's symmetry axis, the top and
bottom end (`labels.OBJECTS`, per part: axis position, `z_bottom`, `z_top`), in the TCP frame in mm, and the probability
that the part is touched at all. Two points give position and axis direction. Labels in simulation come from the true
part pose: `labels.object_keypoints_world` followed by `labels.to_fingertip_frame`.

**Input** (`preprocess.preprocess`, `estimator.difference_images`).
1. The image of the sensor minus a no-contact reference image of the same sensor, so only the deformation remains. The
   same operation is applied to simulated (Taxim) and real images, which removes most of the constant offset between
   them. Simulated images are rounded to 8 bit first, like real camera images.
2. Both images are resized to the model resolution (default 64x48).
3. With `modality="depth"` or `"mask"`, the simulated contact depth (divided by `max_depth_mm`) or contact mask is the
   input instead of colour. That is simulation only; the real sensor has no depth.

**Network** (`model.TactilePoseNet`).
- 4 convolutions (stride 2, GroupNorm, ReLU; 32-64-128-128 channels), pooled to a 3x4 grid. The grid is kept and not
  averaged away, because *where* the contact is decides the answer.
- Two extra input channels hold the pixel coordinates (x, y in [-1, 1]), so the convolutions know where they are.
- With both sensors, the two images go through the same CNN and the features are concatenated.
- A one-hot vector of the part (peg, gear, nut) is appended before the MLP, so one model serves all parts.
- The MLP outputs 6 normalised keypoint coordinates and one contact logit. `kp_mean`/`kp_std` (buffers, stored in the
  checkpoint) map them to mm; `sigmoid(logit)` is the contact probability.

**Output as observation** (`estimator.make_features`). 7 values: the 2 keypoints (x,y,z) in m and the contact probability.
The keypoints are set to zero if the probability is below 0.5, so the policy sees "no contact" as zeros. In simulation,
`add_keypoint_noise` can add a constant per-episode error and noise to mimic the error on the real sensor.

**Training** (`estimator.TactileFeatureExtractor.train_step`, or `scripts/tactile_pose/train.py` of TacEx-Sim2Real).
- Loss: smooth-L1 on the normalised keypoints, only over samples with contact, plus 0.1 x binary cross-entropy for the
  contact logit.
- `empty_prob` (8%) of the samples are replaced by a zero difference image labelled "no contact", since a held part is almost always touched.
- `kp_mean`/`kp_std` are taken from the first batch with contact (std at least 2 mm).
- Two ways to get the data: during RL, every observation of the `...-Tactile-v0` tasks is a training sample and the model is saved to the log directory; or offline, from datasets recorded in simulation and with the real sensor
  (`dataset`, with augmentation), after which the `...-TactilePose-v0` tasks use the frozen model.
- Offline training records its data in the checkpoint (`extra["data"]`: per run the source, part, number of samples,
  grasp ranges, sensor randomization, physics and commits). A task with a frozen model warns if its grasp ranges go
  beyond the recorded ones.
- The grasp pose is randomised at reset (`env.tactile.grasp_ranges`), otherwise the labels hardly vary and the network would learn the mean.

**Checks.** `labels.keypoint_errors` gives the mean keypoint distance, the error per TCP axis and the error of the axis
direction. On the simulated peg a model trained offline reached about 1.9 mm keypoint error (7.8 mm for always predicting the mean) and 3.8 deg axis error. The error on the real sensor is not measured yet.

Checkpoints of the Isaac Lab 2.x estimators: single-sensor ones load. 
Two-sensor RL checkpoints (images stacked as channels) do not, and `gear` checkpoints predict the old 25 mm gear without the grasp stick.
