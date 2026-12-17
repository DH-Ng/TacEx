"""Can two kinematically driven soft pads lift a rigid box in plain Newton (one VBD solver, no Isaac Lab)?

Two 4 mm soft slabs (E 0.15 MPa) have their back layers kinematically driven (absolute position + velocity, see
``newton_soft_pad_drag_test.py``). They squeeze a free rigid box by ``--indentation``, hold, then lift it with gravity on.
Box and pads share one SolverVBD (as ``example_rigid_soft_contact.py``). Prints box z / slip per second.

Run:
uv run --extra isaacsim python scripts/demos/newton/newton_soft_pad_lift_test.py --mus 1 --gui

To compare multiple friction values:
--mus 0.5 1 5

For heavier box:
--mass 1.0
"""

import argparse

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverVBD

parser = argparse.ArgumentParser()
parser.add_argument("--mus", type=float, nargs="+", default=[1.0, 5.0])
parser.add_argument("--mass", type=float, default=0.05)
parser.add_argument("--box", type=float, default=0.03, help="box edge [m]")
parser.add_argument("--indentation", type=float, default=0.001)
parser.add_argument("--lift_speed", type=float, default=0.05)
parser.add_argument("--lift_seconds", type=float, default=1.0)
parser.add_argument("--substeps", type=int, default=8)
parser.add_argument("--ke", type=float, default=1e5)
parser.add_argument("--kd", type=float, default=1e-4)
parser.add_argument("--kf", type=float, default=1e3)
parser.add_argument("--iterations", type=int, default=10)
parser.add_argument("--youngs", type=float, default=0.15e6)
parser.add_argument("--poisson", type=float, default=0.3)
parser.add_argument("--cell", type=float, default=0.001)
parser.add_argument("--alm", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--buffer", type=int, default=8192)
parser.add_argument("--gui", action="store_true", help="Open the Newton GL viewer (needs a display).")
args = parser.parse_args()

T, H, W = 0.004, 0.025, 0.020  # pad thickness (x), height (z), width (y)
K_MU = args.youngs / (2 * (1 + args.poisson))
K_LAMBDA = args.youngs * args.poisson / ((1 + args.poisson) * (1 - 2 * args.poisson))


@wp.kernel
def pin(
    q: wp.array(dtype=wp.vec3),
    qd: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    base: wp.array(dtype=wp.vec3),
    offset: wp.vec3,
    vel: wp.vec3,
):
    k = wp.tid()
    q[ids[k]] = base[k] + offset
    qd[ids[k]] = vel


def run(mu):
    b = newton.ModelBuilder(gravity=-9.81)
    b.default_particle_radius = 5e-5
    half = args.box / 2
    for side in (-1, 1):  # pad slab: thickness along x, front face at x = side*half
        x0 = side * half if side < 0 else side * half
        x0 = -half - T if side < 0 else half
        b.add_soft_grid(
            pos=wp.vec3(x0, -W / 2, -H / 2),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0, 0.0, 0.0),
            dim_x=round(T / args.cell),
            dim_y=round(W / args.cell),
            dim_z=round(H / args.cell),
            cell_x=args.cell,
            cell_y=args.cell,
            cell_z=args.cell,
            density=1100.0,
            k_mu=K_MU,
            k_lambda=K_LAMBDA,
            k_damp=1e-3,
        )
    n_pad = len(b.particle_q)
    body = b.add_body(xform=wp.transform(wp.vec3(0, 0, 0), wp.quat_identity()), label="box")
    cfg = newton.ModelBuilder.ShapeConfig(ke=args.ke, kd=args.kd, kf=args.kf, mu=mu, density=args.mass / args.box**3)
    b.add_shape_box(body, hx=half, hy=half, hz=half, cfg=cfg)
    b.color()
    m = b.finalize()
    m.soft_contact_ke, m.soft_contact_kd, m.soft_contact_kf, m.soft_contact_mu = args.ke, args.kd, args.kf, mu
    m.particle_mu = mu
    solver = SolverVBD(
        model=m,
        iterations=args.iterations,
        particle_enable_self_contact=False,
        particle_enable_tile_solve=False,
        rigid_compliant_alm=args.alm,
        rigid_body_particle_contact_buffer_size=args.buffer,
    )
    s0, s1, ctl = m.state(), m.state(), m.control()
    pipe = newton.CollisionPipeline(m)
    contacts = pipe.contacts()
    q0 = s0.particle_q.numpy().copy()
    left = np.nonzero((q0[:, 0] < -half - T + 1e-5))[0]  # back layer of left pad
    right = np.nonzero((q0[:, 0] > half + T - 1e-5))[0]
    ids = np.concatenate([left, right]).astype(np.int32)
    sign = np.where(ids < 0, 0, 1)
    sgn = np.concatenate([np.ones(len(left)), -np.ones(len(right))])  # +1: moves toward +x (inward)
    ids_w = wp.array(ids, dtype=int)
    base = wp.array(q0[ids], dtype=wp.vec3)
    dt = 1.0 / 60 / args.substeps
    off = {"in": 0.0, "up": 0.0}

    def apply(state, vin, vup):
        # two launches (left inward = +x, right inward = -x): offsets differ in sign, so use two index sets
        for idx, s in ((left, 1.0), (right, -1.0)):
            a = wp.array(idx.astype(np.int32), dtype=int)
            bs = wp.array(q0[idx], dtype=wp.vec3)
            wp.launch(
                pin,
                dim=len(idx),
                inputs=[
                    state.particle_q,
                    state.particle_qd,
                    a,
                    bs,
                    wp.vec3(s * off["in"], 0.0, off["up"]),
                    wp.vec3(s * vin, 0.0, vup),
                ],
            )

    viewer = None
    if args.gui:
        viewer = newton.viewer.ViewerGL()
        viewer.set_model(m)
        viewer.set_camera(pos=wp.vec3(0.12, -0.12, 0.05), pitch=-10.0, yaw=135.0)
    t_sim = 0.0

    def advance(seconds, vin, vup):
        nonlocal s0, s1, t_sim
        for i in range(int(seconds * 60 * args.substeps)):
            off["in"] += vin * dt
            off["up"] += vup * dt
            apply(s0, vin, vup)
            s0.clear_forces()
            pipe.collide(s0, contacts)
            solver.step(s0, s1, ctl, contacts, dt)
            s0, s1 = s1, s0
            apply(s0, vin, vup)
            t_sim += dt
            if viewer is not None and i % args.substeps == 0:
                viewer.begin_frame(t_sim)
                viewer.log_state(s0)
                viewer.end_frame()

    def box_z():
        return float(s0.body_q.numpy()[0][2])

    # pads start flush with the box face; squeeze, hold, lift
    z_hold = None
    m.set_gravity((0.0, 0.0, 0.0))  # box floats while the pads squeeze it
    advance(0.5, args.indentation / 0.5, 0.0)
    advance(0.5, 0.0, 0.0)
    m.set_gravity((0.0, 0.0, -9.81))
    z_hold = box_z()
    out = []
    for k in range(int(args.lift_seconds * 4)):
        advance(0.25, 0.0, args.lift_speed)
        out.append((box_z() - z_hold) * 1000)
    pad_up = args.lift_speed * args.lift_seconds * 1000
    q = s0.particle_q.numpy()
    assert np.all(np.isfinite(q)), "exploded"
    print(
        f"mu={mu:5.2f} box dz per 0.25s [mm]: {' '.join(f'{v:6.1f}' for v in out)} | pads moved {pad_up:.0f} mm | box drop since hold at end: "
        f"{'LIFTED' if out[-1] > 0.8 * pad_up else 'slips'} (box {out[-1]:.1f} mm)"
    )


print(
    f"mass {args.mass} kg box {args.box * 1000:.0f} mm indentation {args.indentation * 1000:.1f} mm ke={args.ke:g} iters={args.iterations} alm={args.alm}"
)
for mu in args.mus:
    run(mu)
