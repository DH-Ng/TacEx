"""Can two pinned soft pads lift a soft cube with VBD particle self-contact? (plain Newton, no Isaac Lab, no robot)

Two gelpad-like slabs (25 x 4 x 21 mm), back faces kinematically driven, squeeze a 50 mm / 50 g soft cube in zero
gravity. Then gravity is switched on and the pads move up. Soft-soft contact is VBD's particle self-contact.

``follow`` is the rise of the cube divided by the rise of the pads: 1 = held, <= 0 = dropped.

Run: ``uv run scripts/demos/newton/newton_soft_cube_grip_test.py`` (Isaac Lab 3.0 env for the newton package, no Kit).

Notes:
- Two pads can lift, but grip is fragile.
- Self-contact might not be a firm enough soft-to-soft contact to rely on yet
 - soft-contact (collision pipeline) -> particles against rigid shapes
 - particle self-contact (triangle and edge contact between any soft surfaces in the model)
    -> is the only way to make that two deformables can touch each other
- Squeezing harder makes it worse
"""

import argparse

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverVBD

parser = argparse.ArgumentParser()
parser.add_argument("--indentation", type=float, default=0.002, help="Travel of each pad beyond first touch [m].")
parser.add_argument("--radius", type=float, default=4e-4, help="Self-contact interaction distance [m].")
parser.add_argument("--margin", type=float, default=2e-2, help="Self-contact detection distance, caps node speed [m].")
parser.add_argument("--exclusion_radius", type=float, default=0.1, help="No contact of nodes this close at rest [m].")
parser.add_argument("--ke", type=float, default=1e4, help="Contact stiffness [N/m].")
parser.add_argument("--mu", type=float, default=5.0)
parser.add_argument("--friction_epsilon", type=float, default=1e-2)
parser.add_argument("--substeps", type=int, default=4, help="Substeps per 1/60 s frame.")
parser.add_argument("--iterations", type=int, default=20)
parser.add_argument("--lift_height", type=float, default=0.05)
parser.add_argument("--lift_speed", type=float, default=0.05)
args = parser.parse_args()

PAD = (25e-3, 4e-3, 21e-3)  # x, thickness, z
CUBE, CUBE_MASS = 0.05, 0.05
NU = 0.45
GAP = 1e-3  # initial gap between pad and cube


def add_block(builder, size, cell, center, youngs, density, particle_radius):
    dims = [max(1, round(s / cell)) for s in size]
    builder.add_soft_grid(
        pos=wp.vec3(*(c - s / 2 for c, s in zip(center, size))),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=dims[0],
        dim_y=dims[1],
        dim_z=dims[2],
        cell_x=size[0] / dims[0],
        cell_y=size[1] / dims[1],
        cell_z=size[2] / dims[2],
        density=density,
        k_mu=youngs / (2.0 * (1.0 + NU)),
        k_lambda=youngs * NU / ((1.0 + NU) * (1.0 - 2.0 * NU)),
        k_damp=0.0,
        particle_radius=particle_radius,
    )


# Built far apart: the exclusion radius is measured between these rest positions and must not cover pad <-> cube.
builder = newton.ModelBuilder(gravity=0.0, up_axis=newton.Axis.Z)
ranges = []
for size, cell, center, youngs, density, radius in (
    (PAD, 1e-3, (1.0, 0.0, 0.0), 0.15e6, 1100.0, 5e-5),  # pad on the -y side
    (PAD, 1e-3, (2.0, 0.0, 0.0), 0.15e6, 1100.0, 5e-5),  # pad on the +y side
    ((CUBE,) * 3, 5e-3, (0.0, 0.0, 0.0), 0.1e6, CUBE_MASS / CUBE**3, 2e-4),
):
    start = builder.particle_count
    add_block(builder, size, cell, center, youngs, density, radius)
    ranges.append(slice(start, builder.particle_count))
builder.color()
left, right, cube = ranges

rest = np.array(builder.particle_q, dtype=np.float32)
start_q = rest.copy()
pinned = np.zeros(len(rest), dtype=bool)
direction = np.zeros(len(rest), dtype=np.float32)  # closing direction along y
for pad, side, x in ((left, -1.0, 1.0), (right, 1.0, 2.0)):
    start_q[pad, 0] -= x
    start_q[pad, 1] += side * (CUBE / 2 + GAP + PAD[1] / 2)
    y = start_q[pad, 1] * side
    pinned[pad] = y > y.max() - 1e-5  # back face
    direction[pad] = -side
for i in np.nonzero(pinned)[0]:
    builder.particle_mass[i] = 0.0
    builder.particle_flags[i] = int(builder.particle_flags[i]) & ~int(newton.ParticleFlags.ACTIVE)

model = builder.finalize()
model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = args.ke, 1e-3, args.mu
solver = SolverVBD(
    model,
    iterations=args.iterations,
    friction_epsilon=args.friction_epsilon,
    particle_enable_self_contact=True,
    particle_self_contact_radius=args.radius,
    particle_self_contact_margin=args.margin,
    particle_rest_shape_contact_exclusion_radius=args.exclusion_radius,
)
state_0, state_1, control = model.state(), model.state(), model.control()
for state in (state_0, state_1):
    state.particle_q.assign(wp.array(start_q, dtype=wp.vec3))

dt = 1.0 / 60.0 / args.substeps
travel = GAP + args.indentation
t_close = travel / 0.01  # 10 mm/s
t_grip = t_close + 0.3
t_lift = t_grip + 0.3  # gravity on, pads still
t_end = t_lift + args.lift_height / args.lift_speed + 0.5
gravity_on = False


def report(label: str, q: np.ndarray, goal: np.ndarray) -> float:
    c = q[cube]
    lag = max(np.linalg.norm(q[p] - goal[p], axis=1).max() for p in (left, right)) * 1000
    print(
        f"  {label:<8} cube z={c[:, 2].mean() * 1000:+7.2f} mm  y-width={(c[:, 1].max() - c[:, 1].min()) * 1000:6.2f} mm"
        f"  height={(c[:, 2].max() - c[:, 2].min()) * 1000:6.2f} mm  pad deflection={lag:6.2f} mm",
        flush=True,
    )
    return float(c[:, 2].mean())


print(f"[CFG] {vars(args)}")
z_grip = 0.0
marks = {"closed": t_close, "gripped": t_grip, "gravity": t_lift, "end": t_end}
for k in range(int(t_end / dt)):
    t = (k + 1) * dt
    goal = start_q.copy()
    goal[:, 1] += direction * min(travel, 0.01 * t)
    rise = min(args.lift_height, max(0.0, t - t_lift) * args.lift_speed)
    goal[direction != 0.0, 2] += rise
    if not gravity_on and t >= t_grip:
        model.set_gravity((0.0, 0.0, -9.81))
        gravity_on = True
    q = state_0.particle_q.numpy()
    q[pinned] = goal[pinned]
    state_0.particle_q.assign(wp.array(q, dtype=wp.vec3))
    state_0.clear_forces()
    solver.step(state_0, state_1, control, None, dt)
    state_0, state_1 = state_1, state_0
    q = state_0.particle_q.numpy()
    q[pinned] = goal[pinned]
    state_0.particle_q.assign(wp.array(q, dtype=wp.vec3))
    for label, mark in list(marks.items()):
        if t >= mark - dt / 2:
            z = report(label, q, goal)
            z_grip = z if label == "gripped" else z_grip
            del marks[label]

z_end = float(state_0.particle_q.numpy()[cube, 2].mean())
print(f"[RESULT] follow={(z_end - z_grip) / args.lift_height:+.2f}")
