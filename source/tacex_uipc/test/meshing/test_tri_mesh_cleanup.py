"""Unit tests for the triangle mesh cleanup (``tacex_uipc.utils.tri_mesh_cleanup``).

Pure numpy/trimesh test, no Isaac Sim app needed:
    python -m pytest source/tacex_uipc/test/meshing/test_tri_mesh_cleanup.py -v
"""

import importlib.util
import pathlib
import sys

import numpy as np
import pytest
import trimesh

# load the module directly: importing the `tacex_uipc` package pulls in Isaac Sim
_spec = importlib.util.spec_from_file_location(
    "tri_mesh_cleanup",
    pathlib.Path(__file__).resolve().parents[2] / "tacex_uipc" / "utils" / "tri_mesh_cleanup.py",
)
tmc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tmc  # needed by the dataclass
_spec.loader.exec_module(tmc)


def _soup(mesh):
    """Unwelded triangle soup (3 own vertices per triangle), as in STL files."""
    points = np.array(mesh.triangles).reshape(-1, 3)
    return points, np.arange(len(points)).reshape(-1, 3)


def _assert_closed(info, volume):
    assert info["is_watertight"] and info["is_winding_consistent"]
    assert info["volume"] == pytest.approx(volume)


def test_welds_triangle_soup():
    points, tris, info = tmc.clean_tri_mesh(*_soup(trimesh.creation.box((1, 2, 3))))
    assert len(points) == 8 and len(tris) == 12
    _assert_closed(info, 6.0)


@pytest.mark.parametrize("flipped", [[0], list(range(12))])
def test_fixes_orientation(flipped):
    points, tris = _soup(trimesh.creation.box((1, 2, 3)))
    tris[flipped] = tris[flipped][:, ::-1]
    _assert_closed(tmc.clean_tri_mesh(points, tris)[2], 6.0)


def test_fills_hole_and_removes_broken_faces():
    points, tris = _soup(trimesh.creation.box((1, 2, 3)))
    tris = np.vstack([tris[1:], tris[1], [3, 3, 4]])  # missing, duplicate and collapsed face
    points_out, tris_out, info = tmc.clean_tri_mesh(points, tris)
    assert len(tris_out) == 12
    _assert_closed(info, 6.0)


def test_keeps_internal_cavity():
    outer = trimesh.creation.box((4, 4, 4))
    inner = trimesh.creation.box((2, 2, 2))
    inner.invert()
    hollow = trimesh.util.concatenate([outer, inner])
    _assert_closed(tmc.clean_tri_mesh(*_soup(hollow))[2], 64.0 - 8.0)


def test_removes_small_components():
    far = trimesh.creation.icosphere(subdivisions=2)
    far.apply_translation((10, 0, 0))
    both = trimesh.util.concatenate([far, trimesh.creation.box((1, 1, 1))])
    cfg = tmc.TriMeshCleanupCfg(remove_small_components_r=0.5)
    _, tris, _ = tmc.clean_tri_mesh(*_soup(both), cfg)
    assert len(tris) == len(far.faces)


def test_warns_for_open_mesh():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    with pytest.warns(UserWarning, match="watertight"):
        tmc.clean_tri_mesh(points, [[0, 1, 2]], tmc.TriMeshCleanupCfg(fill_holes=False))
