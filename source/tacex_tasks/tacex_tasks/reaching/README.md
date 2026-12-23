# Reach task (`TacEx-Reach-Franka-Direct-v0`)

Direct-workflow reaching task: a Franka with GelSight Mini gripper (rigid gelpads) tracks a goal pose with relative
task-space (differential IK) actions. Quaternions are in (x, y, z, w) order.

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 1024 --viz kit
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 1024 --viz kit physics=newton_mjwarp
```

## Fixes in the Isaac Lab 3.0 port

The IK step fed all 9 joints (arm and the 2 finger joints) into the controller, so the finger target followed the
current finger position and nothing held the fingers. Under random actions the finger joints reached about 1.0 (limit
0.04): the fingers flew off. The other changes bring the physics settings in line with Isaac Lab's reach task.

| Change | Why |
|---|---|
| Fingers held at their default position in `_apply_action` | IK delta is zero for fingers, so the target tracked the current position and nothing held them. Under random actions finger joints reached ~1.0 (limit 0.04). |
| `sim.dt = 1/120`, `decimation = 4` (was 1/30, 1) | Same as Isaac Lab's reach task; 30 Hz physics is coarse for contact. |
| Actuator gains 400 / 80 (task override had 80 / 4) | The override contradicted its own "stiff PD" comment. |
| Finger `joint_velocity_limit = 0.2` | The override had dropped the asset's finger velocity limit. |
| `action_scale = (0.05, 0.05, 0.05, 0.5, 0.5, 0.5)` (was 0.5 clamped to +-1) | Relative IK command: 0.5 m steps were far too large. |
| `episode_length_s = 12` | Matches Isaac Lab's reach task. |
| `physics=` preset (`ReachPhysicsCfg`): `physx` (default), `newton_mjwarp` | Backend selectable on the command line. |

Checkpoints trained before these changes do not match the new dynamics.

The finger armature that keeps the fingers stable under contact is part of the gripper asset, see
`docs/source/framework_details/physics_backends.md`. That page also compares PhysX and Newton for this task.

## Impedance variant (`TacEx-Reach-Impedance-Franka-Direct-v0`)

Same action dimensions, goals and rewards, and the same observations plus the position and rotation error to the goal
(37 in total; the policy did not learn the task without them). The arm is moved by
`tacex.controllers.CartesianImpedanceTracker` with fixed gains (500 N/m, 50 Nm/rad), as franky does on the real robot.
Gravity is enabled and the tracker compensates it
(the other task disables gravity instead). `env.pushes.enabled=true` adds random forces and torques on the end effector (`ReachPushCfg`).

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task TacEx-Reach-Impedance-Franka-Direct-v0 --num_envs 1024 env.pushes.enabled=true
```

For the real robot, run the policy at 30 Hz and do what the env does once per step: target = measured pose +
clamp(action, -1, 1) * `action_scale` (position added, rotation vector applied in the root frame), sent to the tracker
with the same gains. The observation error terms are goal - measured position and the axis-angle vector of
goal_quat * inv(measured_quat), both in the root frame. Push by hand with a force above about 25 N to move it away from the target.
Friction and Coriolis forces are not in the sim tracker.
