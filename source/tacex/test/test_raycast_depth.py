# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Ray cast depth of the sensor camera on a Newton model, without Kit."""

import newton
import numpy as np
import pytest
import warp as wp

from tacex.raycast_depth import RaycastDepth

# view and clipping of the GelSight Mini, the gel surface is at 28 mm
VIEW = {"view_size": (0.0203, 0.0152), "view_distance": 0.028, "clipping_range": (0.024, 0.029)}


def make_model(num_envs: int, sphere_z: float, soft: bool):
    """Sensor at the origin looking along -z, a 2 mm sphere and optionally a 4 mm soft pad with its front at 28.5 mm."""
    env = newton.ModelBuilder()
    env.add_body()
    obj = env.add_body(xform=wp.transform((0.0, 0.0, sphere_z), wp.quat_identity()))
    env.add_shape_sphere(obj, radius=0.002)
    if soft:
        env.add_soft_grid(
            pos=wp.vec3(-0.012, -0.014, -0.0285),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=24,
            dim_y=28,
            dim_z=4,
            cell_x=0.001,
            cell_y=0.001,
            cell_z=0.001,
            density=1000.0,
            k_mu=1e4,
            k_lambda=1e4,
            k_damp=0.0,
        )
    builder = newton.ModelBuilder()
    for _ in range(num_envs):
        builder.add_world(env)
    return builder.finalize(), [2 * i for i in range(num_envs)]


def render(model, bodies, state, surface):
    camera = RaycastDepth(model, bodies, wp.transform_identity(), (64, 48), surface=surface, **VIEW)
    return camera, camera.render(state).numpy()[..., 0]


def test_rigid_shape():
    model, bodies = make_model(2, sphere_z=-0.0295, soft=False)
    state = model.state()
    camera, depth = render(model, bodies, state, "object")
    # the sphere protrudes 0.5 mm into the gel, everything else is the far plane
    assert depth[:, 24, 32] == pytest.approx(0.0275, abs=2e-5)
    assert depth[:, 0, 0] == pytest.approx(0.029)

    # the sphere of the second env moves
    body_q = state.body_q.numpy()
    body_q[3, 2] += 0.001
    state.body_q.assign(body_q)
    depth = camera.render(state).numpy()[..., 0]
    assert depth[:, 24, 32] == pytest.approx([0.0275, 0.0265], abs=2e-5)


@pytest.mark.parametrize(
    "add_shape",
    [
        lambda b, body: b.add_shape_box(body, hx=0.002, hy=0.002, hz=0.002),
        lambda b, body: b.add_shape_capsule(body, radius=0.001, half_height=0.001),
        lambda b, body: b.add_shape_cylinder(body, radius=0.002, half_height=0.002),
        lambda b, body: b.add_shape_cone(body, radius=0.002, half_height=0.002),
        lambda b, body: b.add_shape_ellipsoid(body, rx=0.003, ry=0.001, rz=0.002),
    ],
    ids=["box", "capsule", "cylinder", "cone", "ellipsoid"],
)
def test_primitives(add_shape):
    builder = newton.ModelBuilder()
    builder.add_body()
    body = builder.add_body(xform=wp.transform((0.0, 0.0, -0.0295), wp.quat_identity()))
    add_shape(builder, body)
    model = builder.finalize()
    # all of them reach 2 mm towards the camera
    # odd resolution: the center ray hits the apex of the cone
    depth = RaycastDepth(model, [0], wp.transform_identity(), (65, 49), **VIEW).render(model.state()).numpy()[..., 0]
    assert depth[0, 24, 32] == pytest.approx(0.0275, abs=1e-5)
    assert depth[0, 0, 0] == pytest.approx(0.029)


def test_soft_gelpad():
    model, bodies = make_model(3, sphere_z=-0.04, soft=True)
    state = model.state()
    camera, depth = render(model, bodies, state, "soft_gelpad")
    assert depth == pytest.approx(0.0285, abs=1e-5)

    # indent the pad of the second env: the other envs must not change
    positions = state.particle_q.numpy()
    front = (model.particle_world.numpy() == 1) & (abs(positions[:, 2] + 0.0285) < 1e-5)
    positions[front, 2] += 0.001
    state.particle_q.assign(positions)
    depth = camera.render(state).numpy()[..., 0]
    assert depth[1] == pytest.approx(0.0275, abs=1e-5)
    assert depth[[0, 2]] == pytest.approx(0.0285, abs=1e-5)


@pytest.mark.parametrize("flip", [False, True], ids=["looks_down", "looks_up"])
def test_domed_gelpad_sensing_faces(flip, monkeypatch):
    """Casting against the sensing faces only gives the same depth as against all faces of a domed, indented pad."""
    # turns the whole scene by 180 degrees about x, so that the camera looks along +z
    scene = wp.quat(1.0, 0.0, 0.0, 0.0) if flip else wp.quat_identity()
    side = -1.0 if flip else 1.0
    builder = newton.ModelBuilder()
    builder.add_body(xform=wp.transform((0.0, 0.0, 0.0), scene))
    builder.add_soft_grid(
        pos=wp.quat_rotate(scene, wp.vec3(-0.012, -0.014, -0.0285)),
        rot=scene,
        vel=wp.vec3(0.0),
        dim_x=24,
        dim_y=28,
        dim_z=4,
        cell_x=0.001,
        cell_y=0.001,
        cell_z=0.001,
        density=1000.0,
        k_mu=1e4,
        k_lambda=1e4,
        k_damp=0.0,
    )
    # dome of 1 mm on the front face, which is 28.5 mm from the camera at the edges and 29.5 mm in the center
    for i, (x, y, z) in enumerate(builder.particle_q):
        if abs(side * z + 0.0285) < 1e-5:
            height = max(0.0, 1.0 - (x / 0.012) ** 2 - (y / 0.014) ** 2)
            builder.particle_q[i] = wp.vec3(x, y, z - side * 0.001 * height)
    model = builder.finalize()
    state = model.state()
    view = VIEW | {"clipping_range": (0.020, 0.034)}

    def make():
        return RaycastDepth(model, [0], wp.transform_identity(), (64, 48), surface="soft_gelpad", **view)

    camera, all_faces = make(), make()
    # the faces are chosen on the first render
    camera.render(state)
    with monkeypatch.context() as patch:
        patch.setattr("tacex.raycast_depth._sensing_faces", lambda points, tri, forward: np.ones(len(tri), bool))
        all_faces.render(state)
    assert len(camera._soft.indices) < len(all_faces._soft.indices) / 2

    positions = state.particle_q.numpy()
    rest = positions.copy()
    for dent in (0.0, 0.002):
        # a narrow dent into the front face
        front = side * rest[:, 2] < -0.0284
        r2 = (rest[:, 0] - 0.003) ** 2 + rest[:, 1] ** 2
        positions[front, 2] = rest[front, 2] + side * dent * np.exp(-r2[front] / 4e-6)
        state.particle_q.assign(positions)
        depth = camera.render(state).numpy()
        assert depth == pytest.approx(all_faces.render(state).numpy(), abs=1e-6)
        assert depth.max() < 0.034


def test_sensing_faces_follow_the_state():
    """The rest pose of the model need not fit the gelpad to the sensor, e.g. an arm at zero joint positions."""
    model, bodies = make_model(1, sphere_z=-0.04, soft=True)
    state = model.state()
    body_q = model.body_q.numpy()
    body_q[0, 3:] = (1.0, 0.0, 0.0, 0.0)  # the camera of the rest pose looks away from the pad
    model.body_q.assign(body_q)
    camera, depth = render(model, bodies, state, "soft_gelpad")
    assert depth == pytest.approx(0.0285, abs=1e-5)
    assert len(camera._soft.indices) // 3 == 24 * 28 * 2


def test_wrong_sensing_faces_are_dropped(monkeypatch):
    model, bodies = make_model(1, sphere_z=-0.04, soft=True)
    monkeypatch.setattr("tacex.raycast_depth._sensing_faces", lambda points, tri, forward: np.arange(len(tri)) < 10)
    camera, depth = render(model, bodies, model.state(), "soft_gelpad")
    assert depth == pytest.approx(0.0285, abs=1e-5)
    assert camera.render(model.state()).numpy() == pytest.approx(0.0285, abs=1e-5)


def test_ignored_gelpad():
    model, bodies = make_model(2, sphere_z=-0.0295, soft=True)
    count = model.particle_count // 2
    deformables = {f"/World/envs/env_{i}/gelpad": (i * count, count, "volume") for i in range(2)}
    kwargs = dict(deformables=deformables, **VIEW)

    def center(**more):
        camera = RaycastDepth(model, bodies, wp.transform_identity(), (64, 48), **kwargs, **more)
        return camera.render(model.state()).numpy()[:, 24, 32, 0]

    # the pad hides the sphere behind it
    assert center() == pytest.approx(0.0245, abs=1e-5)
    assert center(ignore_expr="/gelpad") == pytest.approx(0.0275, abs=2e-5)
    # the soft gelpad surface is never ignored
    assert center(ignore_expr="/gelpad", surface="soft_gelpad") == pytest.approx(0.0285, abs=1e-5)


def test_rest_depth():
    model, bodies = make_model(2, sphere_z=-0.04, soft=True)
    state = model.state()
    camera, _ = render(model, bodies, state, "soft_gelpad")
    positions = state.particle_q.numpy()
    front = abs(positions[:, 2] + 0.0285) < 1e-5
    camera.capture_rest_depth(state)
    # the resting surface reads as the flat gel at the view distance
    assert camera.render(state).numpy() == pytest.approx(0.028, abs=1e-5)

    positions[front, 2] += 0.001
    state.particle_q.assign(positions)
    assert camera.render(state).numpy() == pytest.approx(0.027, abs=1e-5)


def test_surface_is_checked():
    model, bodies = make_model(1, sphere_z=-0.03, soft=False)
    with pytest.raises(ValueError):
        render(model, bodies, model.state(), "gelpad")
