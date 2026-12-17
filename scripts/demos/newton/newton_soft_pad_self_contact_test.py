"""Do the free nodes of a *pinned* soft pad still follow it with VBD particle self-contact on? (plain Newton, no Isaac Lab)

Minimal version of the ``--soft_cube`` problem of ``pick_up_soft_newton.py``: one gelpad-like slab (25 x 21 x 4 mm) whose
back layer is kinematically driven. It is moved sideways at ``--speed``; ``lag`` is the largest distance of any node from
where a rigid motion would put it (a healthy gel: far below 1 mm).

Cases:
    teleport    the whole pad is first moved by 0.3 m by writing the state (like a reset which places the pads)
    two pads    a second pad is created at the same place and teleported away as well (the Isaac Lab scene spawns both
                gelpads at one position)

Result: with self-contact VBD caps the displacement of every node per substep (penetration-free truncation), so the
free nodes cannot follow pins which move faster than about ``0.85 * margin / 2 * substep rate`` (41 mm/s with the
default 0.4 mm and 240 Hz). Raise ``--margin`` or ``--substeps``, or move slower.

Run: ``python newton_soft_pad_self_contact_test.py`` (Isaac Lab 3.0 env for the newton package, no Kit).
"""

import argparse
import itertools

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverVBD

parser = argparse.ArgumentParser()
parser.add_argument("--speed", type=float, default=0.1, help="Speed of the pinned back layer [m/s].")
parser.add_argument("--seconds", type=float, default=0.5)
parser.add_argument("--substeps", type=int, default=4, help="Substeps per 1/60 s frame.")
parser.add_argument("--iterations", type=int, default=10)
parser.add_argument("--radius", type=float, default=4e-4, help="Self-contact interaction distance [m].")
parser.add_argument("--margin", type=float, default=4e-4, help="Self-contact detection distance [m].")
parser.add_argument("--cell", type=float, default=1e-3, help="Edge length of the grid cells [m].")
parser.add_argument("--youngs", type=float, default=0.15e6)
parser.add_argument(
    "--exclusion_radius",
    type=float,
    default=0.0,
    help="Ignore self-contact between nodes closer than this in the rest shape [m] (0.1: all pairs within one pad).",
)
parser.add_argument(
    "--no_truncation",
    action="store_true",
    help="Skip VBD's penetration-free truncation (self-contact forces stay on, but nodes may pass through).",
)
args = parser.parse_args()

SIZE = (25e-3, 21e-3, 4e-3)
NU = 0.45


def run(self_contact: bool, teleport: bool, pads: int) -> tuple[float, float]:
    """Returns (lag after teleport, lag at the end of the motion) [mm] of the first pad."""
    builder = newton.ModelBuilder(gravity=0.0)
    dims = [round(s / args.cell) for s in SIZE]
    for _ in range(pads):
        builder.add_soft_grid(
            pos=wp.vec3(0.0, 0.0, 0.1),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=dims[0],
            dim_y=dims[1],
            dim_z=dims[2],
            cell_x=SIZE[0] / dims[0],
            cell_y=SIZE[1] / dims[1],
            cell_z=SIZE[2] / dims[2],
            density=1100.0,
            k_mu=args.youngs / (2.0 * (1.0 + NU)),
            k_lambda=args.youngs * NU / ((1.0 + NU) * (1.0 - 2.0 * NU)),
            k_damp=0.0,
            particle_radius=5e-5,
        )
    builder.color()
    n = builder.particle_count // pads
    rest = np.array(builder.particle_q, dtype=np.float32)
    pinned = rest[:, 2] < 0.1 + 1e-6
    for i in np.nonzero(pinned)[0]:
        builder.particle_mass[i] = 0.0
        builder.particle_flags[i] = int(builder.particle_flags[i]) & ~int(newton.ParticleFlags.ACTIVE)
    model = builder.finalize()
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = 1e4, 1e-3, 5.0

    solver = SolverVBD(
        model,
        iterations=args.iterations,
        particle_enable_self_contact=self_contact,
        particle_self_contact_radius=args.radius,
        particle_self_contact_margin=args.margin,
        particle_rest_shape_contact_exclusion_radius=args.exclusion_radius,
    )
    state_0, state_1, control = model.state(), model.state(), model.control()
    dt = 1.0 / 60.0 / args.substeps

    target = rest.copy()
    if teleport:
        for p in range(pads):
            target[p * n : (p + 1) * n, 1] += 0.3 * (p + 1)
        for state in (state_0, state_1):
            state.particle_q.assign(wp.array(target, dtype=wp.vec3))

    def step(offset: float) -> float:
        """One substep with the pins at ``target + offset`` along x; returns the lag of the first pad [mm]."""
        nonlocal state_0, state_1
        goal = target + np.array([offset, 0.0, 0.0], dtype=np.float32)
        q = state_0.particle_q.numpy()
        q[pinned] = goal[pinned]
        state_0.particle_q.assign(wp.array(q, dtype=wp.vec3))
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
        q = state_0.particle_q.numpy()
        q[pinned] = goal[pinned]  # inactive particles are not integrated: keep the other state in sync
        state_0.particle_q.assign(wp.array(q, dtype=wp.vec3))
        return float(np.linalg.norm(q[:n] - goal[:n], axis=1).max() * 1000.0)

    for _ in range(10 * args.substeps):  # at rest
        lag_rest = step(0.0)
    for k in range(int(args.seconds * 60) * args.substeps):
        lag_move = step(args.speed * dt * (k + 1))
    return lag_rest, lag_move


if args.no_truncation:
    _truncate = SolverVBD._penetration_free_truncation

    def _no_truncate(self, particle_q_out=None):
        enabled, self.particle_enable_self_contact = self.particle_enable_self_contact, False
        _truncate(self, particle_q_out)
        self.particle_enable_self_contact = enabled

    SolverVBD._penetration_free_truncation = _no_truncate

wp.init()
print(f"[CFG] {vars(args)}")
# with self-contact a node moves at most 0.85 (relaxation) * margin / 2 between two collision detections (one per substep)
limit = 0.85 * 0.5 * args.margin * 60 * args.substeps
print(
    f"[CFG] predicted speed limit with self-contact: {limit * 1000:.0f} mm/s, pins move at {args.speed * 1000:.0f} mm/s"
)
print(f"{'self_contact':>12} {'teleport':>8} {'pads':>4} | {'lag at rest':>11} {'lag moving':>11}  [mm]")
for self_contact, teleport, pads in itertools.product((False, True), (False, True), (1, 2)):
    if pads == 2 and not teleport:
        continue  # two pads in one place only make sense if they are moved apart
    lag_rest, lag_move = run(self_contact, teleport, pads)
    print(f"{self_contact!s:>12} {teleport!s:>8} {pads:>4} | {lag_rest:11.3f} {lag_move:11.3f}", flush=True)
