# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Newton 1.9: soft pads attached to driven prismatic fingers squeeze a box. Does the grip push the fingers back?

Each finger (world prismatic joint, PD drive) is commanded ``--indent`` into the box face. With reaction forces the
drive deflects (q < target); without, q reaches the target.

Needs Newton 1.9, which the project env does not have. Run from the TacEx root in a temporary env:
    uv venv -p 3.12 /tmp/newton19 && uv pip install -p /tmp/newton19/bin/python 'newton[sim]==1.9.0'
    /tmp/newton19/bin/python scripts/experiments/newton19_attachments.py --mode vbd  # or proxy, admm
"""

import argparse

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM, SolverCoupledProxy

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["vbd", "proxy", "admm"], required=True)
p.add_argument("--stiffness", type=float, default=1e4, help="per-particle attachment [N/m], inf = hard")
p.add_argument("--indent", type=float, default=0.001)
p.add_argument("--kp", type=float, default=2000.0)
p.add_argument("--kd", type=float, default=100.0)
p.add_argument("--substeps", type=int, default=4)
p.add_argument("--iterations", type=int, default=20)
p.add_argument("--admm_iterations", type=int, default=5)
p.add_argument("--rho", type=float, default=50.0)
p.add_argument("--gamma", type=float, default=0.0)
p.add_argument("--baumgarte", type=float, default=0.0)
a = p.parse_args()

T, H, W, HALF, CELL = 0.004, 0.025, 0.020, 0.015, 0.001
E, NU = 0.15e6, 0.3

b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
SolverMuJoCo.register_custom_attributes(b)
SolverVBD.register_custom_attributes(b)
b.default_particle_radius = 5e-5

fingers, joints, pads, anchors = [], [], [], []
for side in (-1, 1):
    center = wp.vec3(side * (HALF + T + 0.002), 0.0, 0.0)  # body 2 mm behind the pad back face
    link = b.add_link(
        xform=wp.transform(center, wp.quat_identity()),
        mass=0.1,
        inertia=wp.mat33(1e-4, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0, 1e-4),
        label=f"finger{side}",
    )
    j = b.add_joint_prismatic(
        parent=-1,
        child=link,
        parent_xform=wp.transform(center, wp.quat_identity()),
        axis=(-float(side), 0.0, 0.0),  # positive q moves inward
        target_q=0.0,
        target_ke=a.kp,
        target_kd=a.kd,
    )
    b.add_articulation([j])
    # small case shape behind the finger body (SolverMuJoCo rejects a view without its own colliding shape)
    b.add_shape_box(
        link,
        xform=wp.transform(wp.vec3(side * 0.008, 0.0, 0.0), wp.quat_identity()),
        hx=0.002,
        hy=0.005,
        hz=0.005,
        cfg=newton.ModelBuilder.ShapeConfig(density=0.0, has_particle_collision=False),
    )
    fingers.append(link)
    joints.append(j)

for side, link in zip((-1, 1), fingers):
    start = len(b.particle_q)
    x0 = -HALF - T if side < 0 else HALF
    b.add_soft_grid(
        pos=wp.vec3(x0, -W / 2, -H / 2),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0, 0.0, 0.0),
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
    pads.append(range(start, len(b.particle_q)))
    back_x = side * (HALF + T)
    center_x = side * (HALF + T + 0.002)
    for i in pads[-1]:
        q = b.particle_q[i]
        if abs(q[0] - back_x) < 1e-5:
            local = (q[0] - center_x, q[1], q[2])
            b.add_attachment_particle_body(i, link, body_point=wp.vec3(*local), stiffness=a.stiffness)
            anchors.append((i, link, local))

box = b.add_body(label="box")
box_joint = b.joint_count - 1
cfg = newton.ModelBuilder.ShapeConfig(ke=1e5, kd=1e-4, kf=1e3, mu=1.0, density=0.05 / (2 * HALF) ** 3)
b.add_shape_box(box, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
b.color()
m = b.finalize()
m.soft_contact_ke, m.soft_contact_kd, m.soft_contact_kf, m.soft_contact_mu = 1e5, 1e-4, 1e3, 1.0
m.particle_mu = 1.0

particles = list(range(m.particle_count))


def vbd(v):
    return SolverVBD(
        model=v,
        iterations=a.iterations,
        particle_enable_self_contact=False,
        particle_enable_tile_solve=False,
        rigid_body_particle_contact_buffer_size=8192,
        rigid_joint_linear_ke=2e7,
        rigid_joint_angular_ke=2e6,
    )


def mjc(v):
    return SolverMuJoCo(model=v, use_mujoco_contacts=True, integrator="implicitfast")


if a.mode == "vbd":
    solver = vbd(m)
else:
    rigid = SolverCoupled.Entry(name="mjc", solver=mjc, bodies=fingers, joints=joints)
    soft = SolverCoupled.Entry(name="vbd", solver=vbd, bodies=[box], joints=[box_joint], particles=particles)
    if a.mode == "proxy":
        solver = SolverCoupledProxy(
            model=m,
            entries=[rigid, soft],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="mjc",
                        destination="vbd",
                        bodies=fingers,
                        collide_interval=1,
                        collision_pipeline=lambda v: newton.CollisionPipeline(v),
                    )
                ],
                iterations=1,
            ),
        )
    else:
        solver = SolverCoupledADMM(
            model=m,
            entries=[rigid, soft],
            coupling=SolverCoupledADMM.Config(
                iterations=a.admm_iterations, rho=a.rho, gamma=a.gamma, baumgarte=a.baumgarte
            ),
        )

s0, s1, ctl = m.state(), m.state(), m.control()
newton.eval_fk(m, m.joint_q, m.joint_qd, s0)
newton.eval_fk(m, m.joint_q, m.joint_qd, s1)
pipe = newton.CollisionPipeline(m)
contacts = pipe.contacts()
tq = [int(m.joint_target_q_start.numpy()[j]) for j in joints]
dt = 1.0 / 60 / a.substeps


def finger_q():
    x = s0.body_q.numpy()[fingers, 0]
    return np.array([x[0] + (HALF + T + 0.002), (HALF + T + 0.002) - x[1]]) * 1000


def attach_error():
    bq, pq = s0.body_q.numpy(), s0.particle_q.numpy()
    return max(np.linalg.norm(pq[i] - (bq[link][:3] + np.array(loc))) for i, link, loc in anchors) * 1000


target = ctl.joint_target_q.numpy()
for step in range(int(2.0 * 60 * a.substeps)):
    cmd = a.indent * min(step * dt / 0.5, 1.0)
    for i in tq:
        target[i] = cmd
    ctl.joint_target_q.assign(target)
    s0.clear_forces()
    pipe.collide(s0, contacts)
    solver.step(s0, s1, ctl, contacts, dt)
    s0, s1 = s1, s0

q = finger_q()
bx = s0.body_q.numpy()[box][:3] * 1000
print(
    f"RESULT mode={a.mode} k={a.stiffness:g} target={a.indent * 1000:.2f}mm finger_q={q[0]:.3f}/{q[1]:.3f}mm "
    f"implied_force={a.kp * (a.indent - q.mean() / 1000):.2f}N attach_err_max={attach_error():.3f}mm "
    f"box=({bx[0]:.2f},{bx[1]:.2f},{bx[2]:.2f})mm finite={bool(np.isfinite(s0.particle_q.numpy()).all())}"
)
