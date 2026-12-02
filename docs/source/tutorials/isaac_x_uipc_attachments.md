You can attach UIPC soft bodies to Isaac Sim rigid bodies to move the soft bodies kinematically.
First, the **attachment points** need to be computed. These are points of the tet mesh that are "close enough" to a Isaac rigid body (to be more precise, its collider actually). For these points we compute the world positions _they should have_ according to the current pose of the rigid body.

A simulation step then looks as follows:
- the rigid body moves and gets a new pose
- according to this position we prescribe what position the attachment points should have
- and the uipc objects move accordingly

Let's take a look at an example.

# Isaac X UIPC Attachments

## The Code

## Two-way Coupling

By default, the attachment is one-way: the rigid body moves the UIPC object, but does not feel it. E.g. a gripper
closes through a UIPC object. With `UipcIsaacCoupling` the forces of the UIPC object act back on the rigid body. It
works with both attachment types, `UipcIsaacAttachments` (soft position constraint) and `UipcIsaacCarrierAttachments`.

### Usage

With a `TacExUipcRobot`, the coupling covers all attached objects in `uipc_objects` (default: `None`, i.e. disabled):

```python
cfg.robot.coupling = UipcIsaacCouplingCfg()
cfg.sim.dt = cfg.uipc_sim.dt  # both simulations need the same time step, otherwise an error is raised
```

Otherwise, create it yourself with the list of attachments:

```python
coupling = UipcIsaacCoupling(uipc_sim, [left_attachment, right_attachment], UipcIsaacCouplingCfg())
```

`robot.write_data_to_sim()` has to be called before every physics step.

PhysX has to apply external forces in every solver iteration: without it, it reports wrong velocities under the
coupling forces, and e.g. a gripper comes to rest pressing much harder than its drive. The coupling enables this if it is
created before the simulation is started (as `TacExUipcRobot` does). If you create it later, set it yourself:

```python
cfg.sim.physx.enable_external_forces_every_iteration = True
```

### Tuning

Start with the defaults of `UipcIsaacCouplingCfg`, they are meant to work without tuning. The coupling logs a warning if
a force is limited by `max_force` / `max_torque` or oscillates from step to step. To search for better settings automatically:

```bash
python scripts/benchmarking/tune_coupling.py --gel_youngs_modulus 0.15
```

It runs the gripping benchmark for several settings, rejects runs which fail (cube not lifted, gripper not in force
balance or not at rest), refines around the best setting and prints it as a config. The result holds for this scene
(Franka gripper, 10 ms steps); check it in yours.

### Gripper with two Gelpads

A single coupling handles both gelpads. Each finger gets its own force, taken from its own gelpad:

- After each UIPC step, one wrench (force and torque) is computed per attachment, with its own low-pass filter and
  limits (`coupling.wrenches[i]`, in the order of the attachments).
- It is applied to the body of the attachment, e.g. `gelsight_mini_case_left` and `gelsight_mini_case_right`, in the
  world frame and with the torque about the body's center of mass. Wrenches of attachments to the same body are summed.
- It takes effect in the next physics step.

While gripping, the two forces point roughly in opposite directions and push the fingers apart. The fingers stop where
the finger drive and the contact force balance, i.e. at a wider gap than commanded. Example (carrier attachment, rigid
cube, forces in N, y is the grip axis):

| Gelpad | x     | y     | z     |
|--------|-------|-------|-------|
| Left   | 0.15  | -3.74 | 0.02  |
| Right  | -0.15 | 3.72  | -0.32 |

The forces are not exact mirror images, since each includes the weight, the friction and the share of the load of its
gelpad.

### How the Forces are computed

- Soft position constraint: from the stretch of the constraint of the attached vertices.
- Carrier: contact forces on the soft body plus its weight (its inertia is neglected).

### Limitations

- Only one coupling per robot: it resets the robot's instantaneous wrench composer before writing, so a second coupling
  would erase the forces of the first one, without an error. The reset also drops other instantaneous wrenches of the
  robot which were set before the UIPC step. Permanent wrenches are kept.
- The coupling is explicit (one step delay). Stiff contacts can cause force peaks or oscillations,
  e.g. the carrier attachment showed a short peak at first contact. See *Tuning*.
- The soft position constraint depends on the time step, and so do the resulting forces. Its
  `constraint_strength_ratio` also has to fit the stiffness of the gel: with 0.15 MPa and 10 ms steps, 100 lets the gel
  slide on the sensor; the benchmark uses 3000.
- Only bodies with attachments feel forces, free Isaac objects do not.
- Single environment only.

### Benchmark

`scripts/benchmarking/benchmark_uipc_attachment.py` compares the attachments and couplings in a gripping task:

```bash
python scripts/benchmarking/benchmark_uipc_attachment.py --attachments carrier carrier_vertex soft_position \
    --couplings none explicit
```

### Comparison Demo

`scripts/demos/coupling/compare_coupling.py` shows no coupling, soft constraint coupling and carrier coupling side by
side:

```bash
python scripts/demos/coupling/compare_coupling.py
```

All robots share one UIPC solver: if the cube of the uncoupled robot is crushed (smaller `--finger_target`), the whole
simulation can crash. Use `--modes soft carrier` then.
