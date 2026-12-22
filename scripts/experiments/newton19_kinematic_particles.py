# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Newton 1.9: three ways of driving the back layer of two soft pads which grip and lift a box.

overwrite: particles stay dynamic, position and velocity are written before and after each step.
inactive:  particle mass and flags are zeroed, position and velocity are written before and after each step.
kinematic: ParticleFlags.KINEMATIC, the end-of-step position goes into control.particle_target_q.

vbd: pads and box in one SolverVBD. proxy: box in MJWarp, pads in VBD, box proxy (SolverCoupledProxy).

Needs Newton 1.9, which the project env does not have. Run from the TacEx root in a temporary env:
    uv venv -p 3.12 /tmp/newton19 && uv pip install -p /tmp/newton19/bin/python 'newton[sim]==1.9.0'
    /tmp/newton19/bin/python scripts/experiments/newton19_kinematic_particles.py --pin kinematic --solver vbd
"""

import argparse

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledProxy

p = argparse.ArgumentParser()
p.add_argument("--pin", choices=["overwrite", "inactive", "kinematic"], required=True)
p.add_argument("--solver", choices=["vbd", "proxy"], default="vbd")
p.add_argument("--mass", type=float, default=0.05)
p.add_argument("--speed", type=float, default=0.05, help="lift speed [m/s]")
p.add_argument("--entry_substeps", type=int, default=1)
a = p.parse_args()

T, H, W, HALF, CELL, INDENT, LIFT = 0.004, 0.025, 0.020, 0.015, 0.001, 0.001, 0.05
E, NU, SUB = 0.15e6, 0.3, 8

b = newton.ModelBuilder()
SolverMuJoCo.register_custom_attributes(b)
b.default_particle_radius = 5e-5
for side in (-1, 1):
    b.add_soft_grid(
        pos=wp.vec3(-HALF - T if side < 0 else HALF, -W / 2, -H / 2),
        rot=wp.quat_identity(),
        vel=wp.vec3(),
        dim_x=round(T / CELL),
        dim_y=round(W / CELL),
        dim_z=round(H / CELL),
        cell_x=CELL,
        cell_y=CELL,
        cell_z=CELL,
        density=1100.0,
        k_mu=E / (2 * (1 + NU)),
        k_lambda=E * NU / ((1 + NU) * (1 - 2 * NU)),
        k_damp=1e-3,
    )
q0 = np.array(b.particle_q, np.float32)
ids = np.nonzero(np.abs(np.abs(q0[:, 0]) - (HALF + T)) < 1e-5)[0]
inward = -np.sign(q0[ids, 0])
for i in ids:
    if a.pin == "kinematic":
        b.particle_flags[i] = int(newton.ParticleFlags.ACTIVE | newton.ParticleFlags.KINEMATIC)
    elif a.pin == "inactive":
        b.particle_flags[i] = 0
        b.particle_mass[i] = 0.0

box = b.add_body(label="box")
box_joint = b.joint_count - 1
cfg = newton.ModelBuilder.ShapeConfig(ke=1e5, kd=1e-4, kf=1e3, mu=1.0, density=a.mass / (2 * HALF) ** 3)
b.add_shape_box(box, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
b.color()
m = b.finalize()
m.soft_contact_ke, m.soft_contact_kd, m.soft_contact_kf, m.soft_contact_mu = 1e5, 1e-4, 1e3, 1.0
m.particle_mu = 1.0


def vbd(v):
    return SolverVBD(
        model=v,
        iterations=10,
        particle_enable_self_contact=False,
        particle_enable_tile_solve=False,
        rigid_body_particle_contact_buffer_size=8192,
    )


if a.solver == "vbd":
    solver = vbd(m)
else:
    solver = SolverCoupledProxy(
        model=m,
        entries=[
            SolverCoupled.Entry(
                name="mjc",
                solver=lambda v: SolverMuJoCo(model=v, integrator="implicitfast"),
                bodies=[box],
                joints=[box_joint],
            ),
            SolverCoupled.Entry(
                name="vbd", solver=vbd, particles=list(range(m.particle_count)), substeps=a.entry_substeps
            ),
        ],
        coupling=SolverCoupledProxy.Config(
            proxies=[
                SolverCoupledProxy.Proxy(
                    source="mjc",
                    destination="vbd",
                    bodies=[box],
                    collide_interval=1,
                    collision_pipeline=lambda v: newton.CollisionPipeline(v),
                )
            ],
            iterations=1,
        ),
    )


@wp.kernel
def write(
    q: wp.array(dtype=wp.vec3),
    qd: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
):
    i = ids[wp.tid()]
    q[i] = pos[wp.tid()]
    qd[i] = vel[wp.tid()]


@wp.kernel
def set_target(target: wp.array(dtype=wp.vec3), ids: wp.array(dtype=int), pos: wp.array(dtype=wp.vec3)):
    target[ids[wp.tid()]] = pos[wp.tid()]


s0, s1, ctl = m.state(), m.state(), m.control()
pipe = newton.CollisionPipeline(m)
contacts = pipe.contacts()
ids_w = wp.array(ids.astype(np.int32), dtype=int)
dt = 1.0 / 60 / SUB
off = np.zeros(2)  # inward, up
err = 0.0


def advance(seconds, vin, vup, check=False):
    global s0, s1, err
    vel = np.zeros((len(ids), 3), np.float32)
    vel[:, 0], vel[:, 2] = inward * vin, vup
    vel_w = wp.array(vel, dtype=wp.vec3)
    n = int(round(seconds / dt))
    for k in range(n):
        start = q0[ids] + np.stack([inward * off[0], 0 * inward, 0 * inward + off[1]], 1).astype(np.float32)
        off[0] += vin * dt
        off[1] += vup * dt
        end = start + vel * dt
        end_w = wp.array(end, dtype=wp.vec3)
        if a.pin == "kinematic":
            wp.launch(set_target, len(ids), inputs=[ctl.particle_target_q, ids_w, end_w])
        else:
            wp.launch(
                write, len(ids), inputs=[s0.particle_q, s0.particle_qd, ids_w, wp.array(start, dtype=wp.vec3), vel_w]
            )
        s0.clear_forces()
        pipe.collide(s0, contacts)
        solver.step(s0, s1, ctl, contacts, dt)
        s0, s1 = s1, s0
        if check and k == n - 1:  # how far the solver moved the pins off their end-of-step position
            err = max(err, float(np.linalg.norm(s0.particle_q.numpy()[ids] - end, axis=1).max()) * 1000)
        if a.pin != "kinematic":
            wp.launch(write, len(ids), inputs=[s0.particle_q, s0.particle_qd, ids_w, end_w, vel_w])


def set_gravity(g):
    m.set_gravity((0.0, 0.0, g))
    solver.notify_model_changed(newton.ModelFlags.MODEL_PROPERTIES)


set_gravity(0.0)
advance(0.5, INDENT / 0.5, 0.0, check=True)
advance(0.5, 0.0, 0.0, check=True)
set_gravity(-9.81)
z0 = float(s0.body_q.numpy()[box][2])
for _ in range(4):
    advance(LIFT / a.speed / 4, 0.0, a.speed, check=True)
dz = (float(s0.body_q.numpy()[box][2]) - z0) * 1000
advance(1.0, 0.0, 0.0, check=True)
hold = (float(s0.body_q.numpy()[box][2]) - z0) * 1000
xy = np.linalg.norm(s0.body_q.numpy()[box][:2]) * 1000
ok = bool(np.isfinite(s0.particle_q.numpy()).all())
print(
    f"RESULT {a.solver:5s} {a.pin:9s} speed={a.speed} mass={a.mass} | lift {dz:6.1f} of {LIFT * 1000:.0f} mm,"
    f" after 1 s hold {hold:6.1f}"
    f" | pin error {err:.4f} mm | box xy drift {xy:.3f} mm | finite={ok}"
)
