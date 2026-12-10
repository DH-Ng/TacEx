"""Tet meshing of triangle meshes with fTetWild.

Uses ``pytetwild``, which is also what Isaac Lab uses to tetrahedralize its volume deformables.
"""

from __future__ import annotations

import numpy as np

from .native_output import isolate_native_output
from .voxel_tet_mesh import boundary_faces, tet_volumes


def ftetwild_tet_mesh(
    points: np.ndarray,
    triangles: np.ndarray,
    stop_quality: float = 8,
    max_its: int = 100,
    epsilon_r: float = 0.01,
    edge_length_r: float = 0.05,
    skip_simplify: bool = True,
    coarsen: bool = True,
    log_level: int = 6,
    log_dir: str | None = None,
):
    """Creates a tet mesh for a triangle surface mesh. See :class:`tacex_uipc.utils.TetMeshCfg` for the parameters.

    Args:
        points: Vertices of the surface mesh, shape (V, 3).
        triangles: Vertex indices of the surface mesh, shape (F, 3).

    Returns:
        tet_points: Vertices of the tet mesh, shape (N, 3).
        tets: Vertex indices of the positively oriented tets, shape (T, 4).
        surf_points: Vertices at the surface of the tet mesh, shape (S, 3).
        surf_triangles: Outward oriented surface triangles, indices w.r.t. ``surf_points``, shape (M, 3).
    """
    try:
        import pytetwild
    except ImportError as e:
        raise ImportError('Tet meshing requires pytetwild: pip install "pytetwild[all]>=0.3.0,<0.4"') from e

    # fTetWild writes `__tracked_surface.stl` into the working directory -> run it in a temporary one
    with isolate_native_output("ftetwild", log_dir=log_dir):
        tet_points, tets = pytetwild.tetrahedralize(
            np.asarray(points, dtype=np.float64),
            np.asarray(triangles, dtype=np.int32).reshape(-1, 3),
            edge_length_fac=edge_length_r,
            epsilon=epsilon_r,
            stop_energy=stop_quality,
            num_opt_iter=max_its,
            simplify=not skip_simplify,
            coarsen=coarsen,
            loglevel=log_level,
            quiet=log_level >= 6,
        )
    tet_points = np.asarray(tet_points, dtype=np.float64)
    tets = np.array(tets, dtype=np.int64)
    if tets.shape[0] == 0:
        raise RuntimeError("fTetWild returned an empty tet mesh. Check that the input mesh is closed.")

    # pytetwild returns inverted tets
    inverted = tet_volumes(tet_points, tets) < 0
    tets[inverted] = tets[inverted][:, [0, 1, 3, 2]]

    faces = boundary_faces(tets)
    surf_ids, surf_triangles = np.unique(faces, return_inverse=True)
    return tet_points, tets, tet_points[surf_ids], surf_triangles.reshape(-1, 3)
