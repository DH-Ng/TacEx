"""Unit tests for the fTetWild based tet meshing (``tacex_uipc.utils.ftetwild_tet_mesh``).

Needs pytetwild, but no Isaac Sim app:
    python -m pytest source/tacex_uipc/test/meshing/test_ftetwild_tet_mesh.py -v
"""

import importlib
import os
import pathlib
import sys
import types

import numpy as np
import pytest

pytest.importorskip("pytetwild")

# load the modules without the `tacex_uipc` package, whose import pulls in Isaac Sim
_pkg = types.ModuleType("tacex_uipc_meshing")
_pkg.__path__ = [str(pathlib.Path(__file__).resolve().parents[2] / "tacex_uipc" / "utils")]
sys.modules[_pkg.__name__] = _pkg
ftm = importlib.import_module("tacex_uipc_meshing.ftetwild_tet_mesh")
vtm = importlib.import_module("tacex_uipc_meshing.voxel_tet_mesh")


def test_cube(tmp_path, monkeypatch, capfd):
    monkeypatch.chdir(tmp_path)
    points = vtm._CORNER_OFFSETS.astype(float)
    tets = vtm._KUHN_TETS.copy()
    neg = vtm.tet_volumes(points, tets) < 0
    tets[neg] = tets[neg][:, [0, 1, 3, 2]]
    triangles = vtm.boundary_faces(tets)

    tet_points, tets, surf_points, surf_triangles = ftm.ftetwild_tet_mesh(points, triangles, edge_length_r=0.3)

    volumes = vtm.tet_volumes(tet_points, tets)
    assert (volumes > 0).all()
    assert volumes.sum() == pytest.approx(1.0, rel=0.02)
    # closed, outward oriented surface: its signed volume is the volume of the mesh
    corners = surf_points[surf_triangles]
    assert np.linalg.det(corners).sum() / 6 == pytest.approx(volumes.sum())
    assert surf_triangles.max() == len(surf_points) - 1

    out, err = capfd.readouterr()
    assert out == "" and err == ""
    assert os.listdir(tmp_path) == []  # no __tracked_surface.stl
