# Assembly tasks with tactile grippers

`TacEx-Assembly-NIST-Franka-v0` is Isaac Lab's NIST Factory env (`IsaacContrib-Factory-Franka`) with the panda hand replaced
by the GelSight Mini gripper (rigid gelpads). Observations, rewards and resets are still the NIST ones; there are no
tactile observations yet.

| Choice | Override | Variants |
|---|---|---|
| Assembly | `presets=` | `nut_thread_m16` (default), `gear_mesh_*`, `rod_insert_*`, `peg_insert_*` |
| Physics | `physics=` | PhysX (default), `newton_mjwarp` |
| Arm actions | `env.actions.arm_action=` | `impedance` (default), `impedance_variable`, `impedance_anisotropic`, `joint_pos` (NIST's relative joint positions) |

`impedance` uses `tacex.controllers.CartesianImpedanceTracker` (franky's Cartesian impedance control). This is task space
control: the policy commands delta end-effector poses, not joint positions. `impedance_variable` adds 2 actions which
scale the translational and rotational stiffness by up to 3x.

The 6 pose actions are clamped to [-1, 1] and smoothed (`ema_factor`, see below):

- Actions 1-3: position delta of the `TCP`, up to 2 cm per axis (`position_scale`).
- Actions 4-6: rotation delta as a rotation vector in the robot's root frame, up to 0.097 rad per component
  (`rotation_scale`).

Once per env step the target is set to the *measured* `TCP` pose plus this delta. On every physics step the tracker
pulls the `TCP` towards the target like a spring-damper and outputs joint torques; the joint PD gains are zero. Since the
target is relative to the measured pose, the delta also limits how hard the arm pushes during contact.

| Arm actions | Action dim | Stiffness | Damping |
|---|---|---|---|
| `impedance` | 6 | fixed at the tracker defaults | not an action, critical |
| `impedance_variable` | 8 | actions 7 and 8 | not an action, stays critical for the chosen stiffness |
| `impedance_anisotropic` | 10 | actions 7-10: x/y, z, rx/ry, rz | like `impedance_variable` |

The two stiffness actions are clamped to [-1, 1] and scale the default translational (action 7) and rotational
(action 8) stiffness by `3 ** action`, i.e. from 1/3x to 3x. Each is shared by all three axes. The `ema_factor`
smoothing does not apply to them; the tracker smooths gain changes itself.

### Stiffness groups

`stiffness_groups` is a tuple of groups; each group is a tuple of axis indices and gets **one** stiffness action. The
indices refer to the tracker's 6-vector in the robot root frame:

| index | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| axis | x | y | z | rx | ry | rz |

- `((0, 1, 2), (3, 4, 5))` (default, `impedance_variable`): one translational and one rotational action, 8 actions in total.
- `((0, 1), (2,), (3, 4), (5,))` (`impedance_anisotropic`): x/y, z, rx/ry and rz, 10 actions in total.

The action of a group is clamped to [-1, 1] and scales the default stiffness of every axis in the group by
`stiffness_range ** a`; the result is then clamped to the tracker's stiffness limits. The stiffness actions come after the
6 pose actions, in the order of the groups. An axis in no group keeps its default stiffness; an axis in two groups raises
an error.

`impedance_anisotropic` splits the axes into the groups x/y, z, rx/ry and rz (`stiffness_groups`, root frame), e.g. compliant
laterally and stiff along the insertion axis. The resulting stiffness of every axis is clamped to the tracker's
`translational_stiffness_limits` (10-3000 N/m) and `rotational_stiffness_limits` (1-300 Nm/rad), the range of the Franka
Cartesian impedance interface.

Translation and rotation have their own scale because they are separate gains of the tracker (N/m and Nm/rad). The
policy can, for example, be compliant in translation during contact and stay stiff in rotation to keep a peg upright.

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TacEx-Assembly-NIST-Franka-v0 --num_envs 1024 --viz none \
    presets=peg_insert_8mm
```

Differences to the NIST robot:

- The controlled and observed frame is `TCP`, the centre between the gelpads.
- The arm joints have armature 0.1, which the impedance controller needs.
- `env.task.tilt_change_interval_s=[1.0,3.0]` turns the grasped part between the fingers during the episode, after a
  random time in this range [s], while it is above the hole. The new tilt is drawn from the tilt range of the reset.
- The arm joints have friction, fitted to the real Panda (`assets/robot_cfg.py`). The tasks with a grasped part scale it
  by 0.5 to 1.5 per joint at every reset, disable with `env.events.joint_friction=null`.
- The colliders keep the rest offsets of the USD, so the gripper indents the gelpads by at most 2.5 mm.
- The two fingers are not mechanically coupled (the NIST asset has a mimic joint).
- The global GPU physics buffers are sized for a 16 GB GPU. Set `env.gpu_memory_gb` for another size: PhysX buffers
  scale up and down with it, Newton buffers only down.
- On Newton the friction cone is elliptic with `impratio` 10.

## Layout

| Path | Content |
|---|---|
| `__init__.py` | Gym registrations |
| `env_cfg.py` | NIST Factory env with the TacEx robot and arm actions, base of the other tasks |
| `tasks/` | Tasks with a grasped part |
| `mdp/` | Arm action term, reset events, observations, rewards and logged metrics |
| `assets/` | Robot and part configurations |
| `agents/` | RL agent configurations |
| `episode_video.py` | Env which records whole episodes |

## Tasks with a grasped part

| Task | Part | Success | Episode |
|---|---|---|---|
| `TacEx-Assembly-PegInsert-Franka-v0` | 8 mm peg into a 25 mm deep hole | 1 mm above the seated pose | 10 s |
| `TacEx-Assembly-GearMesh-Franka-v0` | medium gear onto its shaft, between the small and large gear | 1 mm above the seated pose | 20 s |
| `TacEx-Assembly-NutThread-Franka-v0` | M16 nut onto its bolt (2 mm pitch) | 2.5 mm below the bolt tip | 30 s |

The task design of the Isaac Lab 2.x Factory tasks on the NIST env: same physics backends and arm actions as above, but
the episode starts with the part between the closed fingers, above the fixed part. `tasks/grasped_env_cfg.py` holds what the
tasks share, each `*_env_cfg.py` next to it describes its task with a `GraspedTaskCfg`.

The parts are those of the real setup, not the NIST ones (see `assets/factory_assets.py`):

- The Isaac Lab Factory parts: `factory_peg_8mm` and `factory_hole_8mm` (25 mm deep, 9 mm bore with chamfer), the gear
  base with its three gears, and the M16 nut and bolt.
- The medium gear has a stick with two flats (16 mm apart) on its hub, 50 mm overall like the peg, which it is grasped by. Print
  `tacex_assets/data/Props/factory_gear_medium_stick/factory_gear_medium_stick.stl` standing on its teeth (licence next
  to it).
- A 150 x 150 x 12.7 mm plate with screw holes on a 25 mm grid instead of the NIST board. The fixed part is on its centre
  (the hole block is screwed on with 4 screws), the plate lies on the table. The table is 1 cm below the robot base
  (`TABLE_HEIGHT`), so the bottom of the hole is 6 mm above the base. The position of the fixed part is randomized in sim.

To build the real setup, print `tacex_assets/data/Props/factory_plate_150mm.stl` as it is oriented (nut pockets on the
bed), solid or with many walls and high infill so that it does not give under the screws. Push M6 nuts into the pockets
under the holes you use and screw the parts on from above (M6 x 16 for the hole block; check the length for the gear
base). The plate has to lie flat and be fixed to the table. The STL and the USD come from
`scripts/tools/assets/make_factory_plate.py`.

- **Reset:** gripper down, part offset in the gripper (not tilted, see `_HELD_TILT`). The plate is 0.3-0.7 m in front of
  the robot and up to 0.2 m to the side. The states are sampled once into a bank of 4096, which is what makes resets
  cheap.

  | Task | Gelpad centre above the tip, sideways | Gripper yaw | Plate yaw |
  |---|---|---|---|
  | peg | 65-85 mm, 50 mm | ±90 deg | any |
  | gear | 55-75 mm, 50 mm | ±29 deg (fingers clear of the other gears) | ±15 deg |
  | nut | 15-22 mm, 20 mm | 92-138 deg (room to screw in clockwise) | any |

- **Limits:** with the impedance actions, the target stays within 5 cm to the side of the tip and in the height range
  `target_z` of the task, and the gripper tilts at most 10 deg from vertical (yaw is free). The box is centred on the
  noisy position of the fixed part, so it works on the real robot, which has to apply the same limits. Start the policy
  inside the box: from outside, the target jumps to its edge and the arm moves there. The measured pose can leave the
  limits slightly under contact.
- **Observations:** the actor gets the end-effector pose relative to a noisy (1 mm) position of the tip of the fixed part, its velocity and the
  last action. The critic also gets the true poses of part and hole. Tactile signals: see [below](#tactile-observations).
- **Reward:** the 2.x keypoint terms plus bonuses for an engaged and an inserted part, a term for centring the part over
  the tip and one for the insertion depth of a centred part, a dead-end penalty, and small penalties on the
  executed action and its change. No gravity curriculum.
- **Policy:** `rsl_rl` PPO with LSTM actor and critic, 512 envs.

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TacEx-Assembly-PegInsert-Franka-v0 --viz none physics=newton_mjwarp
```

`Curriculum/success_rate` and `Curriculum/engaged_rate` in the training log are the shares of episodes ending inserted
or engaged.

With variable stiffness, `Curriculum/stiffness/<axes>` is the commanded stiffness of each group averaged over the episode
(N/m for `x`, `y`, `z`, Nm/rad for `rx`, `ry`, `rz`). `<axes>_phase` only averages the steps near the tip, with the part at
most 5 mm above it.

These envs have no assembly `presets=`. The impedance actions are smoothed as in 2.x (`env.actions.arm_action.ema_factor`, default
0.125, 1 disables it), so a policy running on the real robot needs the same filter at 25 Hz. Unlike 2.x, roll and pitch of the
gripper are limited instead of locked, so that the policy can correct a tilted part.

## Tactile observations

`TacEx-Assembly-{PegInsert,GearMesh,NutThread}-Franka-Tactile-v0` and `...-TactilePose-v0` are the tasks above with an
observation group `tactile` (7 values): two keypoints on the axis of the held part in the TCP frame and a contact
probability, estimated from the GelSight Mini(s) by `tacex.tactile_pose`. The critic also gets the true keypoints.

| Task | Estimator |
|---|---|
| `Tactile` | trained on the rollouts, saved to `<log dir>/feature_extractor_*` |
| `TactilePose` | frozen, from `env.tactile.extractor.checkpoint_path`; errors are added to its output |

```bash
uv run --no-sync isaaclab train --rl_library rsl_rl --task TacEx-Assembly-PegInsert-Franka-Tactile-v0 --viz none
```

`env.tactile.*` selects the sensors (`right`, `left`, `both`), the input (`rgb`, `depth`, `mask`) and more, see
`TactileCfg` in `tasks/tactile_env_cfg.py`.

- With Newton, the gelpads are compliant through `gelpad_timeconst` and `gelpad_friction` of the task (event
  `set_gelpad_compliance`), the same for all parts: about 1.1-1.4 mm indentation, PhysX gets 2.5 mm. Override with
  `env.task.gelpad_timeconst=...`; 0.02-0.03 drops the part in some envs.
- By default the sensor cameras are rendered with Isaac RTX, so these tasks need Isaac Sim, also with Newton physics.
  With Newton they also run without Isaac Sim, with the depth of the sensors ray cast against the Newton model
  (`tacex.raycast_depth`, same depth as RTX):

  ```bash
  uv run --no-sync isaaclab train --rl_library rsl_rl --task TacEx-Assembly-PegInsert-Franka-Tactile-v0 --viz none \
      physics=newton_mjwarp env.tactile.depth_source=raycast env.render_marker=null
  ```

  `env.render_marker=null` is needed, else Isaac Sim is started anyway.
- The peg is grasped 1 cm lower than in the task without tactile observations, else its end is outside the sensor view.
- Camera rendering limits the number of envs; lower `--num_envs` if the GPU runs out of memory.

### Playing a policy with the estimator visualization

```bash
uv run --no-sync isaaclab play --rl_library rsl_rl --task TacEx-Assembly-PegInsert-Franka-TactilePose-v0 --num_envs 4 \
    --viz newton_gl physics=newton_mjwarp env.tactile.depth_source=raycast env.render_marker=null \
    env.tactile.debug_vis=true 'env.tactile.marker_offset=[0.0,0.07,0.0]' \
    env.tactile.extractor.checkpoint_path=$PWD/checkpoints/tactile_pose/peg_right_rgb.pt \
    --checkpoint <policy>/model_<iteration>.pt
```

- `env.tactile.extractor.checkpoint_path` is the estimator, `--checkpoint` the policy. The policy has to be trained on a
  `Tactile` or `TactilePose` task; those of the tasks without tactile observations have other inputs. For a policy from
  W&B, see [W&B logging](../../../../docs/source/tutorials/wandb_logging_rl.md).
- Tactile images: in the viewer sidebar, open "Tactile", enter the envs (e.g. `0`) and tick "Show image window".
- Keypoints: true (red) and estimated (blue), shifted by `marker_offset` from the part, only shown during contact.
- Nut: use the `NutThread` task and `nut_right_rgb.pt`.

### Gear meshing and nut threading

The gear task has only been checked with a scripted controller, no policy has been trained on it yet. The reward scales,
thresholds and start ranges of both tasks are first values.

- Gear: the actor does not observe the yaw of the base, which is why it varies little.
- Nut: the goal is "nut threaded: ≥ 2.5 mm below the tip", the start of the thread, as the wrist cannot turn endlessly
  (see [What counts as success](#what-counts-as-success-nut-threading)). Newton threads less reliably than PhysX
  (the nut sticks more often), so prefer PhysX (the default) for this task.

### What counts as success (nut threading)

An episode is a success if, **at its end**, the nut is at least 2.5 mm below the bolt tip and its axis is less than 2.5 mm
sideways of the bolt's. The episode does not stop at success. Tilt is not checked, and neither is the angle turned.
Placed and pushed without turning, the nut settles about 2.2 mm below the tip.

All metrics are shares of the episodes ending that deep and centred:

| `Curriculum/` | Below the bolt tip | Meaning |
|---|---|---|
| `engaged_rate` | 2.0 mm | the nut is on the bolt, no turning needed |
| `success_rate_2x_depth` | 2.25 mm | success depth of the 2.x Factory task, for comparison. Logged only |
| `success_rate` | 2.5 mm | **success**: nut threaded |
| `screwed_rate` | 3.0 mm | screwed further than needed |

The depth stands in for "the nut is on the thread", which a pull upwards tests directly. With
`scripts/demos/assembly/screw_after_policy.py` (`held_after_policy`) after an early policy (64 envs, Newton), a nut counts as held if
it is not dropped and rises less than 2 mm:

| | Turning | Yaw held |
|---|---|---|
| Held by the thread | 52 | 11 |
| 2.5 mm deep (held) | 38 (38) | 1 (0) |
| 2.25 mm deep (held) | 54 (49) | 4 (0) |

So `success_rate` rarely counts a nut which comes off, but misses some which are held.

**Why `success_rate_2x_depth` at 2.25 mm:**

- It is the depth at which the 2.x Factory task counted success (`0.375 * pitch` above its target, 3 mm below the tip),
  so results can be compared at the same depth. 2.x also required a gripper yaw, which this metric does not check, and
  ran on PhysX.
- It is closer to the number of held nuts than 2.5 mm (54 vs 52 counted, 49 of them held).

It is not the success criterion, as it is only 0.05 mm below where an unturned nut settles: more of the counted nuts come
off, and a small change of the physics or the parts could let unturned nuts count. Some nuts are held without turning, so the pull alone does not prove threading. The `threaded`
rates which the script prints need a scripted turn of more than 90 deg and are 0 with `--turns 0`.

### One-way yaw (nut threading)

With `unidirectional_yaw=True` in the `GraspedTaskCfg` (only the nut task), the impedance actions turn the gripper
only clockwise, seen from above, as in the 2.x Factory task. The smoothed yaw action `a` in [-1, 1] (action 6,
rotation about the root z axis) sets the yaw target to the measured yaw plus `-0.5 * (a + 1) * rotation_scale`, once per env step:

| `a` | Yaw target relative to the measured yaw |
|---|---|
| -1 | 0, hold |
| 0 | -0.049 rad, half speed |
| 1 | -0.097 rad, full speed |

The nut task holds for every `a` up to -0.8 (`yaw_hold_below`) and turns linearly faster from there.

- **Why:** the random yaw actions of an untrained policy cancel out, so it does not find the turning which success
  needs. With the mapping it screws from the start and only has to learn when to slow down or stop.
- Only the commanded rotation is remapped. The last-action observation and the action penalties use the unmapped
  actions.
- A policy running on the real robot needs the same mapping.
- The reset leaves the wrist most of a turn, turning on for a whole episode is more. The yaw fades out 0.3 rad before
  the limit of `panda_joint7` and stops 0.1 rad before it (`yaw_joint_margin`). A policy on the real robot needs the
  same stop. Disable it with `env.actions.arm_action.yaw_joint_margin=null` (`env.task.*` overrides do not reach the
  action term). Nullspace control (`nullspace_stiffness` of the task, off) did not help against the elbow motion.
- `scripts/tools/teleop_env.py` inverts the mapping, so dragging the gizmo counterclockwise holds the yaw.
- `joint_pos` actions are not affected.

### Debugging the env and its rewards

With `--viz newton_gl` the env shows floating plot windows of the reward terms, actions and offsets of one env
(`tacex.utils.live_plot_windows`); red lines mark the ends of episodes.

`scripts/tools/teleop_env.py` drives a single env by dragging a gizmo, through the action space of the env. It changes
reward weights and parameters while running ("Save values" writes them to a json file, they are not written back to the
config), and records trajectories ("Start recording" / "Stop and save"; `--record` selects what is stored besides the
trajectory). Pick one under "recording" in the Teleop window to replay it, which compares the reward sums with the recorded ones. `--task` takes any manager-based env.

With "Manual episodes" (default) an episode starts with the play button, from the current state, and lasts one episode
length, shown by a timeline. Before and after it the arm can be moved, e.g. to choose the start pose, without being
recorded. Pause stops the sim. A running recording is saved at the end of the episode.

| Teleop control | Action |
|---|---|
| Drag the gizmo | move the target pose |
| I / K, J / L | jog the target forward / back, left / right, relative to the camera |
| U / O | jog the target up / down |
| Shift (hold) | jog 5x slower |
| "Snap upright" / "Keep upright" | point the gripper straight down, once / permanently |
| "Move in gripper frame" | gizmo handles and jog keys follow the gripper axes: I / K ±x, J / L ±y, U / O retract / advance |
| "Hold to move" or M | with "Move only while held" ticked, the sim only runs while held |

The keys are also listed at the top of the Teleop window under "Teleop controls". The Newton viewer's own keys (WASD, QE and the
arrows for the camera, Space to pause rendering) stay as they are.

```bash
uv run --no-sync python scripts/tools/teleop_env.py --viz newton_gl physics=newton_mjwarp
uv run --no-sync python scripts/tools/teleop_env.py --viz none physics=newton_mjwarp --replay logs/teleop/<file>.pt
```

## Videos

With `--video`, each clip of these tasks holds exactly one episode of env `viewer.env_index`
(see `episode_video.py`). `--video_interval` requests a clip every N env steps, which then starts with
the next episode and ends when it does. `--video_length` does not set the clip length in training.
For `play`, set it to at least the number of env steps of one episode, otherwise the clip is cut off.

Download and combine the videos of a W&B run with `scripts/tools/wandb_videos.py`.
