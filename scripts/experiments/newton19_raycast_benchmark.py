# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Depth of a GelSight-like camera on a moving rigid indenter: TacEx RaycastDepth vs Newton SensorCamera (warp, OptiX).

Needs Newton 1.9, which the project env does not have. Run from the TacEx root in a temporary env:
    uv venv -p 3.12 /tmp/newton19 && uv pip install -p /tmp/newton19/bin/python 'newton[sim]==1.9.0'
    /tmp/newton19/bin/python scripts/experiments/newton19_raycast_benchmark.py

BACKENDS=warp,optix adds OptiX, which needs newton[optix] and a driver with OptiX 9.1 (R590+), and
supports neither particles nor deformable surfaces.
"""

import importlib.util
import math
import os
import sys
import time
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.sensors import SensorCamera

spec = importlib.util.spec_from_file_location(
    "raycast_depth", Path(__file__).resolve().parents[2] / "source/tacex/tacex/raycast_depth.py"
)
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)

W, H, DIST, NEAR, FAR = 320, 240, 0.029, 0.024, 0.034
VH = 0.0173
VW = VH * W / H
FRAMES = 100


def build(num_envs, segments):
    proto = newton.ModelBuilder()
    proto.add_body(label="camera")
    obj = proto.add_body(label="indenter")
    mesh = newton.Mesh.create_sphere(0.005, num_latitudes=segments, num_longitudes=segments, compute_inertia=False)
    proto.add_shape_mesh(obj, mesh=mesh)
    b = newton.ModelBuilder()
    for _ in range(num_envs):
        b.add_world(proto)
    return b.finalize(), mesh.indices.size // 3


def poses(num_envs):
    """body_q of every frame: the indenter circles in the gel, 0.5..1.5 mm deep."""
    q = np.zeros((FRAMES, 2 * num_envs, 7), np.float32)
    q[..., 6] = 1.0
    for f in range(FRAMES):
        phase = 2 * math.pi * f / 50 + np.arange(num_envs)
        q[f, 1::2, 0] = 0.004 * np.cos(phase)
        q[f, 1::2, 1] = 0.004 * np.sin(phase)
        q[f, 1::2, 2] = -(DIST - 0.001 - 0.0005 * np.sin(3 * phase) + 0.005)
    return [wp.array(x, dtype=wp.transform) for x in q]


def measure(state, frames, render):
    """Mean ms per update (pose write not timed) and the depth of a few frames [mm], misses at the far plane."""
    total, keep = 0.0, []
    for i in range(-5, FRAMES):
        state.body_q.assign(frames[i % FRAMES])
        wp.synchronize()
        t = time.perf_counter()
        out = render(state)
        wp.synchronize()
        if i >= 0:
            total += time.perf_counter() - t
            if i % 20 == 0:
                d = out.numpy().reshape(-1, H, W)[:4].copy()
                d[(d <= 0.0) | (d > FAR)] = FAR
                keep.append(d * 1000)
    return total / FRAMES * 1000, np.stack(keep)


def run(num_envs, segments):
    model, tris = build(num_envs, segments)
    state = model.state()
    frames = poses(num_envs)
    results = {}

    tacex = rd.RaycastDepth(
        model, list(range(0, 2 * num_envs, 2)), wp.transform_identity(), (W, H), (VW, VH), DIST, (NEAR, FAR)
    )
    results["tacex"] = measure(state, frames, tacex.render)

    rays = SensorCamera.compute_camera_rays_pinhole(W, H, fov=2 * math.atan(VH / 2 / DIST))
    transforms = wp.array([wp.transform_identity()] * num_envs, dtype=wp.transform)
    depth = wp.zeros((num_envs, H, W), dtype=wp.float32)
    for backend in os.environ.get("BACKENDS", "warp").split(","):
        camera = SensorCamera(model, backend=backend, clipping_range=(NEAR, FAR), load_textures=False)
        state.body_q.assign(frames[0])
        model.bvh_build_shapes(state, backend=backend)

        def render(s, camera=camera, backend=backend):
            model.bvh_refit_shapes(s, backend=backend)
            camera.update(s, transforms, rays, forward_depth_image=depth)
            return depth

        results[backend] = measure(state, frames, render)
        if backend == "optix":
            print("  optix out_of_cell:", model.optix_shapes.out_of_cell)

    ref = results["tacex"][1]
    for name, (ms, d) in results.items():
        contact = (ref < DIST * 1000 - 0.05) | (d < DIST * 1000 - 0.05)
        err = np.abs(d - ref)[contact]
        print(
            f"RESULT envs={num_envs} tris={tris} {name}: {ms:.3f} ms/update"
            f" | contact px {contact.mean():.3f} err vs tacex mm mean {err.mean():.5f} max {err.max():.4f}"
        )


def soft_check():
    b = newton.ModelBuilder()
    b.add_soft_grid(
        pos=wp.vec3(),
        rot=wp.quat_identity(),
        vel=wp.vec3(),
        dim_x=2,
        dim_y=2,
        dim_z=2,
        cell_x=0.002,
        cell_y=0.002,
        cell_z=0.002,
        density=1000.0,
        k_mu=1e5,
        k_lambda=1e5,
        k_damp=0.0,
    )
    m = b.finalize()
    try:
        camera = SensorCamera(m, backend="optix")
        rays = SensorCamera.compute_pinhole_camera_rays(8, 8, 0.6)
        camera.update(
            m.state(),
            wp.array([wp.transform_identity()], dtype=wp.transform),
            rays,
            forward_depth_image=wp.zeros((1, 8, 8), dtype=wp.float32),
        )
        print("RESULT soft mesh with optix: rendered")
    except RuntimeError as e:
        print("RESULT soft mesh with optix: RuntimeError:", str(e)[:200])


if __name__ == "__main__":
    if "optix" in os.environ.get("BACKENDS", ""):
        soft_check()
    for segments in (64, 512):
        for num_envs in (1, 64, 512):
            run(num_envs, segments)
            sys.stdout.flush()
