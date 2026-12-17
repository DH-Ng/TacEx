"""Does Newton's VBD particle-shape contact produce Coulomb friction? (plain Newton, no Isaac Lab, no robot)

A soft block rests on a static ramp (box shape tilted by ``--angle``). For Coulomb friction the block slides if
``tan(angle) > mu`` and sticks otherwise. The script sweeps mu and prints the sliding distance along the slope.

Run: ``python newton_soft_friction_test.py`` (needs the Isaac Lab 3.0 env for the newton package, no Kit).
"""

import argparse

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverVBD

parser = argparse.ArgumentParser()
parser.add_argument("--angle", type=float, default=30.0, help="Ramp angle [deg].")
parser.add_argument("--mus", type=float, nargs="+", default=[0.1, 0.3, 0.45, 0.7, 1.0, 2.0])
parser.add_argument("--seconds", type=float, default=2.0)
parser.add_argument("--substeps", type=int, default=16)
parser.add_argument("--ke", type=float, default=1e5, help="Particle-shape contact stiffness.")
parser.add_argument("--kd", type=float, default=1e-4)
parser.add_argument("--kf", type=float, default=1e3, help="Friction stiffness (Model.soft_contact_kf).")
parser.add_argument("--iterations", type=int, default=10)
parser.add_argument("--k_mu", type=float, default=1e5, help="Block shear stiffness [Pa].")
parser.add_argument("--cell", type=float, default=0.01)
parser.add_argument("--particle_radius", type=float, default=0.002)
args = parser.parse_args()

theta = np.deg2rad(args.angle)
q = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(theta))
R = np.array([[np.cos(theta), 0, np.sin(theta)], [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
down_slope = R @ np.array([1.0, 0.0, 0.0])
normal = R @ np.array([0.0, 0.0, 1.0])


def run(mu: float) -> float:
    builder = newton.ModelBuilder()
    builder.default_particle_radius = args.particle_radius
    cfg = newton.ModelBuilder.ShapeConfig(ke=args.ke, kd=args.kd, kf=args.kf, mu=mu)
    half_thickness = 0.02
    builder.add_shape_box(
        -1, xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), q), hx=0.6, hy=0.4, hz=half_thickness, cfg=cfg, label="ramp"
    )
    nx, ny, nz = 8, 8, 4
    corner = normal * (half_thickness + 0.5 * args.particle_radius) + R @ np.array([-nx * args.cell / 2, -ny * args.cell / 2, 0.0])
    builder.add_soft_grid(
        pos=wp.vec3(*map(float, corner)),
        rot=q,
        vel=wp.vec3(0.0, 0.0, 0.0),
        dim_x=nx,
        dim_y=ny,
        dim_z=nz,
        cell_x=args.cell,
        cell_y=args.cell,
        cell_z=args.cell,
        density=1000.0,
        k_mu=args.k_mu,
        k_lambda=5.0 * args.k_mu,
        k_damp=0.1,
    )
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
        rigid_body_particle_contact_buffer_size=1024,
    )
    state_0, state_1, control = model.state(), model.state(), model.control()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    dt = 1.0 / 60.0 / args.substeps
    start = state_0.particle_q.numpy().mean(axis=0)
    for _ in range(int(args.seconds * 60 * args.substeps)):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, dt)
        state_0, state_1 = state_1, state_0
    end = state_0.particle_q.numpy().mean(axis=0)
    assert np.all(np.isfinite(end)), "exploded"
    return float((end - start) @ down_slope)


print(f"ramp {args.angle:.0f} deg -> Coulomb: slides if mu < tan(angle) = {np.tan(theta):.2f}")
print(f"ke={args.ke:g} kd={args.kd:g} kf={args.kf:g} iterations={args.iterations} seconds={args.seconds}")
free = 0.5 * 9.81 * np.sin(theta) * args.seconds**2
for mu in args.mus:
    s = run(mu)
    expected = "slides" if mu < np.tan(theta) else "sticks"
    print(f"mu={mu:4.2f}  slid {s * 1000:8.1f} mm   (frictionless: {free * 1000:.0f} mm)  expected: {expected}")
