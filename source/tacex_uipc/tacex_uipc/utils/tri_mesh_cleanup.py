"""Cleanup of triangle meshes before they are tetrahedralized.

STL based assets are often "triangle soups" (every triangle has its own 3 vertices), so the surface is not connected and
looks open to meshing tools. :func:`clean_tri_mesh` welds such vertices, removes broken faces, makes the orientation
consistent and closes small holes.

This module only depends on numpy and trimesh, so it can be used/tested without Isaac Sim.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass
class TriMeshCleanupCfg:
    """Settings of :func:`clean_tri_mesh`.

    A plain dataclass (instead of an Isaac Lab ``configclass``) to keep this module independent of Isaac Sim.
    """

    merge_tol_r: float = 1e-6
    """Vertex merge tolerance, relative to the diagonal of the bounding box.

    Vertices are merged if they are equal after rounding to the corresponding number of decimals. ``0`` merges exact
    duplicates only.
    """

    remove_degenerate: bool = True
    """Remove collapsed, zero area and duplicate faces.

    Zero area faces whose removal would open a closed surface are kept.
    """

    fix_winding: bool = True
    """Make the face orientation consistent, with normals pointing out of the solid (inwards for internal cavities)."""

    fill_holes: bool = True
    """Close small holes (boundary loops of 3 or 4 edges)."""

    remove_small_components_r: float | None = None
    """If set, remove disconnected parts with less than this fraction of the faces of the largest part."""

    verbose: bool = False
    """Print a summary of the changes."""


def clean_tri_mesh(
    points: np.ndarray, triangles: np.ndarray, cfg: TriMeshCleanupCfg | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Welds and repairs a triangle mesh.

    Args:
        points: Vertex positions, shape (N, 3).
        triangles: Vertex indices, shape (M, 3) or flat.
        cfg: Cleanup settings. Defaults to :class:`TriMeshCleanupCfg`.

    Returns:
        points: The cleaned vertex positions (float64), shape (N', 3).
        triangles: The cleaned triangles (uint32), shape (M', 3).
        info: Vertex/face counts before and after, ``is_watertight``, ``is_winding_consistent`` and ``volume``.
    """
    cfg = cfg if cfg is not None else TriMeshCleanupCfg()
    points = np.array(points, dtype=np.float64).reshape(-1, 3)
    triangles = np.array(triangles, dtype=np.int64).reshape(-1, 3)
    info = {"num_vertices_in": len(points), "num_faces_in": len(triangles)}

    mesh = trimesh.Trimesh(vertices=points, faces=triangles, process=False)

    # weld vertices
    diag = float(np.linalg.norm(np.ptp(points, axis=0)))
    tol = cfg.merge_tol_r * diag
    digits = int(np.floor(-np.log10(tol))) if tol > 0 else 15
    mesh.merge_vertices(digits_vertex=digits)

    if cfg.remove_degenerate:
        f = mesh.faces
        mesh.update_faces((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0]))
        mesh.update_faces(mesh.unique_faces())
        valid = mesh.nondegenerate_faces(height=tol if tol > 0 else 1e-15)
        if not valid.all():
            reduced = mesh.copy()
            reduced.update_faces(valid)
            # removing a zero area face with 3 different vertices can leave a gap (T-junction)
            if reduced.is_watertight or not mesh.is_watertight:
                mesh = reduced

    if cfg.remove_small_components_r is not None:
        labels = _component_labels(mesh)
        counts = np.bincount(labels)
        mesh.update_faces(counts[labels] >= cfg.remove_small_components_r * counts.max())

    mesh.remove_unreferenced_vertices()

    if cfg.fill_holes and not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)

    if cfg.fix_winding:
        if not mesh.is_winding_consistent:
            trimesh.repair.fix_winding(mesh)
        _orient_components(mesh)

    info.update(
        num_vertices=len(mesh.vertices),
        num_faces=len(mesh.faces),
        is_watertight=bool(mesh.is_watertight),
        is_winding_consistent=bool(mesh.is_winding_consistent),
        volume=float(mesh.volume),
    )
    if not info["is_watertight"]:
        warnings.warn("Triangle mesh is not watertight after cleanup, the tet mesh may not match the surface.")
    if cfg.verbose:
        print(f"Tri mesh cleanup: {info}")

    return np.array(mesh.vertices, dtype=np.float64), np.array(mesh.faces, dtype=np.uint32), info


def _component_labels(mesh: trimesh.Trimesh) -> np.ndarray:
    """Index of the connected component (via shared edges) of every face."""
    components = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)))
    labels = np.zeros(len(mesh.faces), dtype=np.int64)
    for i, faces in enumerate(components):
        labels[faces] = i
    return labels


def _orient_components(mesh: trimesh.Trimesh):
    """Orients every closed part outwards, or inwards if it bounds a cavity (nested in an odd number of parts)."""
    if len(mesh.faces) == 0:
        return
    labels = _component_labels(mesh)
    parts = [np.flatnonzero(labels == i) for i in range(labels.max() + 1)]
    tris = mesh.triangles
    faces = np.array(mesh.faces)
    flipped = False
    for i, part in enumerate(parts):
        sub = mesh.submesh([part], append=True)
        if not sub.is_watertight:
            continue
        query = tris[part[0]].mean(axis=0)
        depth = sum(_is_inside(query, tris[other]) for j, other in enumerate(parts) if j != i)
        if sub.volume * (-1) ** depth < 0:
            faces[part] = faces[part][:, ::-1]
            flipped = True
    if flipped:
        mesh.faces = faces


def _is_inside(point: np.ndarray, triangles: np.ndarray) -> bool:
    """Ray parity test of a point against a closed surface."""
    # arbitrary direction, unlikely to hit an edge or vertex of axis aligned geometry
    direction = np.array([0.5377, 0.6142, 0.5774])
    v0 = triangles[:, 0]
    e1 = triangles[:, 1] - v0
    e2 = triangles[:, 2] - v0
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    hit = det != 0
    inv = 1.0 / det[hit]
    s = point - v0[hit]
    u = np.einsum("ij,ij->i", s, p[hit]) * inv
    q = np.cross(s, e1[hit])
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", e2[hit], q) * inv
    return bool(np.count_nonzero((u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)) % 2)
