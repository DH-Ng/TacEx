"""Does friction act through a *pinned* soft pad? (plain Newton, no Isaac Lab, no robot)

A soft gelpad-like slab (25 x 20 x 4 mm) has its back layer kinematically driven (like the gelpad pins in
``pick_up_soft_newton.py``). The front face is pressed ``--indentation`` into a static rigid wall, then the whole
slab is dragged sideways along the wall. If friction acts, the front face sticks to the wall and the slab
shears: the front layer lags behind the back layer. ``lag / drag`` is 1 for a perfect grip and 0 for free sliding.
``Ft/N`` is the tangential over the normal force estimated from the pad elasticity; Coulomb says ``Ft/N <= mu``.

Run: ``python newton_soft_pad_drag_test.py`` (Isaac Lab 3.0 env for the newton package, no Kit).
"""

import argparse

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverVBD

parser = argparse.ArgumentParser()
parser.add_argument("--mus", type=float, nargs="+", default=[0.05, 0.3, 1.0, 5.0])
parser.add_argument("--indentation", type=float, default=0.001)
parser.add_argument("--drag_speed", type=float, default=0.05, help="[m/s]")
parser.add_argument("--drag_seconds", type=float, default=1.0)
parser.add_argument("--substeps", type=int, default=8)
parser.add_argument("--ke", type=float, default=1e4)
parser.add_argument("--kd", type=float, default=1e-3)
parser.add_argument("--kf", type=float, default=1e3)
parser.add_argument("--iterations", type=int, default=10)
parser.add_argument("--youngs", type=float, default=0.15e6)
parser.add_argument("--poisson", type=float, default=0.3)
parser.add_argument("--no_wall", action="store_true", help="Control: wall far away.")
parser.add_argument("--cell", type=float, default=0.001)
parser.add_argument("--particle_radius", type=float, default=5e-5)
args = parser.parse_args()

SIZE = (0.025, 0.020, 0.004)
K_MU = args.youngs / (2 * (1 + args.poisson))
K_LAMBDA = args.youngs * args.poisson / ((1 + args.poisson) * (1 - 2 * args.poisson))
AREA = SIZE[0] * SIZE[1]


@wp.kernel
def pin_back(
    particle_q: wp.array(dtype=wp.vec3),
    particle_qd: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    base: wp.array(dtype=wp.vec3),
    offset: wp.vec3,
    velocity: wp.vec3,
):
    """Kinematic back layer: exact target position and velocity (writing the position alone is partly undone by VBD)."""
    k = wp.tid()
    i = ids[k]
    particle_q[i] = base[k] + offset
    particle_qd[i] = velocity


def run(mu: float):
    builder = newton.ModelBuilder(gravity=0.0)
    builder.default_particle_radius = args.particle_radius
    cfg = newton.ModelBuilder.ShapeConfig(ke=args.ke, kd=args.kd, kf=args.kf, mu=mu)
    nx, ny, nz = (round(s / args.cell) for s in SIZE)
    builder.add_soft_grid(
        pos=wp.vec3(-SIZE[0] / 2, -SIZE[1] / 2, 0.0),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=nx,
        dim_y=ny,
        dim_z=nz,
        cell_x=args.cell,
        cell_y=args.cell,
        cell_z=args.cell,
        density=1100.0,
        k_mu=K_MU,
        k_lambda=K_LAMBDA,
        k_damp=1e-3,
        fix_bottom=True,
    )
    # the wall is above the pad: its lower face is at the pad front (z = thickness) before the press
    hz = 0.05
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0, 0.0, SIZE[2] + hz + (10.0 if args.no_wall else 0.0)), wp.quat_identity()), hx=0.2, hy=0.2, hz=hz, cfg=cfg)
    builder.color()
    model = builder.finalize()
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_kf = args.ke, args.kd, args.kf
    model.soft_contact_mu = mu
    model.particle_mu = mu
    solver = SolverVBD(
        model=model,
        iterations=args.iterations,
        particle_enable_self_contact=False,
        particle_enable_tile_solve=False,
        rigid_body_particle_contact_buffer_size=4096,
    )
    s0, s1, control = model.state(), model.state(), model.control()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    q0 = s0.particle_q.numpy().copy()
    back = np.nonzero(q0[:, 2] < 1e-9)[0].astype(np.int32)
    front = np.nonzero(q0[:, 2] > SIZE[2] - 1e-9)[0]
    back_ids = wp.array(back, dtype=int)
    back_base = wp.array(q0[back], dtype=wp.vec3)
    offset = np.zeros(3)
    dt = 1.0 / 60.0 / args.substeps

    def pin(state, velocity):
        wp.launch(
            pin_back,
            dim=len(back),
            inputs=[state.particle_q, state.particle_qd, back_ids, back_base, wp.vec3(*map(float, offset)), wp.vec3(*map(float, velocity))],
        )

    def advance(n, delta):
        nonlocal s0, s1
        for _ in range(n):
            offset[:] += delta
            velocity = np.asarray(delta) / dt
            pin(s0, velocity)
            s0.clear_forces()
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, control, contacts, dt)
            s0, s1 = s1, s0
            pin(s0, velocity)

    press_steps = int(0.5 * 60 * args.substeps)
    advance(press_steps, (0.0, 0.0, args.indentation / press_steps))  # press: back layer moves towards the wall
    x_front_0 = s0.particle_q.numpy()[front, 0].mean()
    drag_steps = int(args.drag_seconds * 60 * args.substeps)
    advance(drag_steps, (args.drag_speed * dt, 0.0, 0.0))
    q = s0.particle_q.numpy()
    assert np.all(np.isfinite(q)), "exploded"
    drag = args.drag_speed * args.drag_seconds
    print(f"  [debug] back moved {(q[back, 0].mean() - q0[back, 0].mean()) * 1000:.1f} mm, front moved {(q[front, 0].mean() - x_front_0) * 1000:.1f} mm, mid layer moved {(q[(q0[:, 2] > 0.0015) & (q0[:, 2] < 0.0025), 0].mean() - q0[(q0[:, 2] > 0.0015) & (q0[:, 2] < 0.0025), 0].mean()) * 1000:.1f} mm")
    lag = drag - (q[front, 0].mean() - x_front_0)
    compress = SIZE[2] - (q[front, 2].mean() - q[back, 2].mean() + args.indentation)
    normal = (K_LAMBDA + 2 * K_MU) * AREA * args.indentation / SIZE[2]
    tangential = K_MU * AREA * lag / SIZE[2]
    return lag / drag, tangential / normal, normal, q[front, 2].max() - (SIZE[2] + args.indentation) * 0


print(f"indentation {args.indentation * 1000:.1f} mm, drag {args.drag_speed * args.drag_seconds * 1000:.0f} mm, ke={args.ke:g} kf={args.kf:g}")
for mu in args.mus:
    grip, ratio, normal, _ = run(mu)
    print(f"mu={mu:5.2f}  lag/drag={grip:5.2f}  Ft/N={ratio:5.2f}  (N about {normal:.2f} N)  Coulomb limit Ft/N <= {mu}")
