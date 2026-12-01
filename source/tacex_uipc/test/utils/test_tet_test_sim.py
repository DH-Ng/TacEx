"""Tests of the standalone test simulations (``tacex_uipc.utils.tet_test_sim``).

libuipc on the GPU, no Isaac Sim app needed:
    python -m pytest source/tacex_uipc/test/utils/test_tet_test_sim.py -v
"""

import importlib
import pathlib
import sys
import types

import numpy as np
import pytest
import warp as wp

pytest.importorskip("uipc")
wp.init()
if not wp.is_cuda_available():
    pytest.skip("libuipc needs a CUDA device", allow_module_level=True)

# load the modules without the `tacex_uipc` package, whose import pulls in Isaac Sim
_pkg = types.ModuleType("tacex_uipc_sim")
_pkg.__path__ = [str(pathlib.Path(__file__).resolve().parents[2] / "tacex_uipc" / "utils")]
sys.modules[_pkg.__name__] = _pkg
tts = importlib.import_module("tacex_uipc_sim.tet_test_sim")
vtm = importlib.import_module("tacex_uipc_sim.voxel_tet_mesh")


def _box(size, resolution=4):
    mesh = tts.trimesh.creation.box(size)
    points, tets, _, _ = vtm.voxel_tet_mesh(mesh.vertices, mesh.faces, resolution=resolution, conservative=False)
    return points, tets


def _run(sim, frames):
    for _ in range(frames):
        sim.step()
    points = sim.points
    assert np.isfinite(points).all()
    assert vtm.tet_volumes(points, sim.tets).min() > 0
    return points


def test_drop():
    sim = tts.TetTestSim(tts.TetTestSimCfg(scenario="drop", drop_height=0.002), *_box((0.01, 0.01, 0.01)))
    assert sim.points == pytest.approx(sim.rest_points)
    assert sim.rest_points[:, 2].min() == pytest.approx(0.002)
    points = _run(sim, 60)
    assert 0.0 < points[:, 2].min() < 0.0005  # landed and rests above the ground
    assert sim.time == pytest.approx(0.6)
    sim.close()


@pytest.mark.parametrize("indenter", tts.INDENTERS)
def test_indenter(indenter):
    cfg = tts.TetTestSimCfg(scenario="indenter", indenter=indenter, depth=0.001, press_time=0.3)
    sim = tts.TetTestSim(cfg, *_box((0.01, 0.01, 0.01)))
    assert len(sim.fixed_vertices) > 0
    tool_start = sim.other_surface[0][:, 2].min()
    points = _run(sim, 45)
    moved = np.linalg.norm(points - sim.rest_points, axis=1)
    assert moved[sim.fixed_vertices].max() < 1e-6
    assert 0.0006 < moved.max() < 0.0025
    assert tool_start - sim.other_surface[0][:, 2].min() == pytest.approx(0.0012, abs=1e-4)  # gap + depth
    sim.close()


@pytest.mark.parametrize("flip", [False, True])
def test_gelpad(flip):
    gel = _box((0.02, 0.02, 0.004), resolution=10)
    obj_points, obj_tets = _box((0.006, 0.006, 0.006), resolution=2)
    cfg = tts.TetTestSimCfg(scenario="gelpad", depth=0.001, press_time=0.3, flip_object=flip)
    sim = tts.TetTestSim(cfg, obj_points + [0.05, 0.05, 0.05], obj_tets, other=gel)
    assert sim.other_surface[0][:, :2].mean(axis=0) == pytest.approx([0.0, 0.0], abs=1e-4)  # centered over the gel
    points = _run(sim, 45)
    assert (sim.rest_points[:, 2] - points[:, 2]).max() > 0.0006
    sim.close()


@pytest.mark.parametrize("shape", ["tilted", "off_center_bump"])
def test_gelpad_shapes_start_at_contact(shape):
    gel_points, gel_tets = _box((0.02, 0.02, 0.004), resolution=10)
    top = gel_points[:, 2] > 0.0019
    if shape == "tilted":
        gel_points[:, 2] += 0.2 * gel_points[:, 0] * (gel_points[:, 2] + 0.002) / 0.004
    else:  # high point far away from the center, below the object there is only the flat part
        bump = top & (gel_points[:, 0] > 0.007)
        gel_points[bump, 2] += 0.003
    obj_points, obj_tets = _box((0.006, 0.006, 0.006), resolution=2)
    cfg = tts.TetTestSimCfg(scenario="gelpad", depth=0.001, press_time=0.3)
    sim = tts.TetTestSim(cfg, obj_points, obj_tets, other=(gel_points, gel_tets))
    obj, faces = sim.other_surface
    gel_faces = vtm.boundary_faces(sim.tets)
    distance = vtm._query_surface(tts._surface_samples(obj, faces, 1e-4), sim.rest_points, gel_faces, "cpu")[1].min()
    assert 5e-5 < distance < 4e-4  # starts right above the surface, independent of the highest point
    points = _run(sim, 45)
    assert np.linalg.norm(points - sim.rest_points, axis=1).max() > 0.0006
    sim.close()


def test_invalid_setup():
    mesh = _box((0.01, 0.01, 0.01), resolution=2)
    with pytest.raises(ValueError):
        tts.TetTestSim(tts.TetTestSimCfg(scenario="gelpad"), *mesh)
    with pytest.raises(ValueError):
        tts.TetTestSim(tts.TetTestSimCfg(scenario="fly"), *mesh)
    with pytest.raises(ValueError):
        tts.TetTestSim(tts.TetTestSimCfg(scenario="indenter", indenter="cone"), *mesh)
    for invalid in (dict(poisson_rate=0.6), dict(youngs_modulus=0.0), dict(dt=-0.01)):
        with pytest.raises(ValueError, match=next(iter(invalid))):
            tts.TetTestSim(tts.TetTestSimCfg(**invalid), *mesh)
