"""Unit tests for the tet mesh metrics (``tacex_uipc.utils.tet_mesh_metrics``).

Pure numpy/warp test, no Isaac Sim app needed:
    python -m pytest source/tacex_uipc/test/meshing/test_tet_mesh_metrics.py -v
"""

import importlib
import pathlib
import sys
import types

import numpy as np
import pytest

# load the modules without the `tacex_uipc` package, whose import pulls in Isaac Sim
_pkg = types.ModuleType("tacex_uipc_meshing")
_pkg.__path__ = [str(pathlib.Path(__file__).resolve().parents[2] / "tacex_uipc" / "utils")]
sys.modules[_pkg.__name__] = _pkg
tmm = importlib.import_module("tacex_uipc_meshing.tet_mesh_metrics")
vtm = importlib.import_module("tacex_uipc_meshing.voxel_tet_mesh")


def _cube_tets(size=1.0):
    """Unit cube split into 6 positively oriented tets, plus its boundary mesh."""
    points = vtm._CORNER_OFFSETS * size
    tets = vtm._KUHN_TETS.copy()
    neg = vtm.tet_volumes(points, tets) < 0
    tets[neg] = tets[neg][:, [0, 1, 3, 2]]
    return points.astype(float), tets, vtm.boundary_faces(tets)


def test_exact_mesh():
    points, tets, surface = _cube_tets(2.0)
    m = tmm.compute_tet_mesh_metrics(points, tets, points, surface)
    assert (m.num_tets, m.num_points, m.num_surface_triangles, m.num_inverted_tets) == (6, 8, 12, 0)
    assert m.input_closed and m.surface_closed
    assert m.volume == pytest.approx(8.0) and m.volume_ratio == pytest.approx(1.0)
    assert m.max_deviation == pytest.approx(0.0, abs=1e-5)
    assert 0.0 < m.min_quality <= m.mean_quality < 1.0


def test_deviation_of_shrunk_mesh():
    points, tets, surface = _cube_tets()
    shrunk = 0.5 + 0.8 * (points - 0.5)  # every face moves inwards by 0.1
    m = tmm.compute_tet_mesh_metrics(shrunk, tets, points + 0.0, surface)
    assert m.max_deviation_to_input == pytest.approx(0.1, abs=1e-5)
    assert m.max_deviation_to_tet == pytest.approx(0.1 * 3**0.5, abs=1e-5)  # input corners
    assert m.volume_ratio == pytest.approx(0.8**3)


def test_open_input_and_inverted_tet():
    points, tets, surface = _cube_tets()
    tets[0] = tets[0][[0, 1, 3, 2]]
    m = tmm.compute_tet_mesh_metrics(points, tets, points, surface[1:])
    assert not m.input_closed and m.input_volume is None and m.volume_ratio is None
    assert m.num_inverted_tets == 1 and m.min_quality < 0


def test_regular_tet_quality():
    points = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    assert abs(tmm.tet_quality(points, np.array([[0, 1, 2, 3]]))[0]) == pytest.approx(1.0)


def test_quality_colors():
    colors = tmm.quality_colors(np.array([-0.2, 0.0, 0.2, 0.4, 0.8, 1.0]))
    np.testing.assert_allclose(colors[:2], [tmm.INVERTED_TET_COLOR] * 2)
    stops = [c for _, c in tmm.QUALITY_COLOR_STOPS]
    np.testing.assert_allclose(colors[2], np.mean(stops[:2], axis=0))
    np.testing.assert_allclose(colors[3:], [stops[1], stops[2], stops[2]])


def test_edge_min_values_and_boundary_tet_ids():
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    edges = np.array([[1, 0], [1, 2], [4, 3], [0, 4]])
    values = tmm.edge_min_values(tets, np.array([0.9, 0.2]), edges)
    np.testing.assert_allclose(values, [0.9, 0.2, 0.2, np.inf])

    faces, ids = vtm.boundary_faces(tets, return_tet_ids=True)
    assert len(faces) == 6 and np.bincount(ids).tolist() == [3, 3]
    assert all(set(face) <= set(tets[i]) for face, i in zip(faces, ids))
