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
- The colliders keep the rest offsets of the USD, so the gripper indents the gelpads by at most 2.5 mm.
- The two fingers are not mechanically coupled (the NIST asset has a mimic joint).
- The global GPU physics buffers are sized for a 16 GB GPU. Set `env.gpu_memory_gb` for another size: PhysX buffers
  scale up and down with it, Newton buffers only down.
- On Newton the friction cone is elliptic with `impratio` 10.

## `TacEx-Assembly-Grasped-Franka-v0`: insertion with a grasped part

The task design of the Isaac Lab 2.x Factory task on the NIST env: same physics backends and arm actions as above, but
the episode starts with the part between the closed fingers, right above the fixed asset.

The parts are those of the real setup, not the NIST ones (see `factory_assets.py`):

- The Isaac Lab Factory `factory_peg_8mm` and `factory_hole_8mm` (25 mm deep, 9 mm bore with chamfer).
- A 150 x 150 x 12.7 mm plate with screw holes on a 25 mm grid instead of the NIST board. The hole block is screwed to
  its centre with 4 screws, the plate lies on the table. The table is 1 cm below the robot base
  (`TABLE_HEIGHT`), so the bottom of the hole is 6 mm above the base. The hole is at any yaw and within 0.1 m to the side in sim.

To build the real setup, print `tacex_assets/data/Props/factory_plate_150mm.stl` as it is oriented (nut pockets on the
bed), solid or with many walls and high infill so that it does not give under the screws. Push M6 nuts into the pockets
under the holes you use and screw the parts on from above (M6 x 16 for the hole block; check the length for the gear
base). The plate has to lie flat and be fixed to the table. The STL and the USD come from
`scripts/tools/make_factory_plate.py`.

- **Reset:** gelpad centre 40-60 mm above the hole and up to 50 mm to the side, gripper down with yaw up to 90 deg,
  part offset in the gripper (not tilted, see
  `_HELD_TILT`). The hole is 0.5-0.6 m in front of the robot (NIST also places it where the elbow hits its
  limit). The states are sampled once into a bank of 4096, which is what makes resets cheap.
- **Limits:** with the impedance actions, the target stays within 5 cm to the side of the hole, from 5 cm below to
  7 cm above its tip, and the gripper tilts at most 10 deg from vertical (yaw is free). The box is centred on the noisy
  hole position, so it works on the real robot, which has to apply the same limits. Start the policy inside the box:
  from outside, the target jumps to its edge and the arm moves there. The measured pose can leave the limits slightly
  under contact.
- **Observations:** the actor gets the end-effector pose relative to a noisy (1 mm) hole position, its velocity and the
  last action. The critic also gets the true poses of part and hole. No tactile signal yet.
- **Reward:** the 2.x keypoint terms plus bonuses for an engaged and an inserted part, a term for centring the part over
  the hole and one for the insertion depth of a centred part, penalty and recovery terms, and small penalties on the
  executed action and its change. No gravity curriculum.
- **Policy:** `rsl_rl` PPO with LSTM actor and critic, 512 envs.

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TacEx-Assembly-Grasped-Franka-v0 --viz none physics=newton_mjwarp
```

`Curriculum/success_rate` and `Curriculum/engaged_rate` in the training log are the shares of episodes ending inserted
or engaged.

This env has no assembly `presets=`. Engaged and inserted are 22.5 mm and 1 mm above the seated pose, as in 2.x. The impedance actions are smoothed as in 2.x (`env.actions.arm_action.ema_factor`, default
0.125, 1 disables it), so a policy running on the real robot needs the same filter at 25 Hz. Unlike 2.x, roll and pitch of the
gripper are limited instead of locked, so that the policy can correct a tilted part.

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
