"""Quality metrics of a tet mesh w.r.t. the triangle mesh it was computed from.

This module only depends on numpy and warp, so it can be used/tested without Isaac Sim.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from .voxel_tet_mesh import _query_surface, boundary_faces, tet_volumes

QUALITY_COLOR_STOPS = ((0.0, (0.9, 0.0, 0.0)), (0.4, (1.0, 0.75, 0.0)), (0.8, (0.0, 0.7, 0.1)))
"""(quality, RGB) stops of :func:`quality_colors`, interpolated linearly and constant outside."""
INVERTED_TET_COLOR = (1.0, 0.0, 1.0)
"""Color of inverted and flat tets (quality <= 0)."""


@dataclass
class TetMeshMetrics:
    """Metrics of a tet mesh. Lengths and volumes are in the unit of the given points."""

    num_points: int
    num_tets: int
    num_surface_triangles: int
    """Number of boundary triangles of the tet mesh."""
    num_input_points: int
    num_input_triangles: int
    input_closed: bool
    """Whether every edge of the input mesh is shared by exactly two triangles (with welded vertices)."""
    surface_closed: bool
    """Same for the boundary of the tet mesh."""

    volume: float
    """Total volume of the tets."""
    input_volume: float | None
    """Volume enclosed by the input mesh. ``None`` if it is not closed."""

    min_tet_volume: float
    mean_tet_volume: float
    max_tet_volume: float
    num_inverted_tets: int
    """Tets with zero or negative volume."""
    min_quality: float
    """Mean ratio quality: 1 for a regular tet, 0 for a flat one, negative for an inverted one."""
    mean_quality: float

    max_deviation_to_tet: float
    """Max distance of the input surface to the tet mesh surface (large if features are missing)."""
    mean_deviation_to_tet: float
    max_deviation_to_input: float
    """Max distance of the tet mesh surface to the input surface (large if the tet mesh sticks out)."""
    mean_deviation_to_input: float

    @property
    def max_deviation(self) -> float:
        """Max surface deviation in both directions (sampled Hausdorff distance)."""
        return max(self.max_deviation_to_tet, self.max_deviation_to_input)

    @property
    def volume_ratio(self) -> float | None:
        """Tet mesh volume relative to the input volume."""
        if self.input_volume is None or self.input_volume == 0:
            return None
        return self.volume / self.input_volume


def tet_quality(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Mean ratio quality ``12 (3 V)^(2/3) / sum(edge length^2)`` with the sign of the volume."""
    volumes = tet_volumes(points, tets)
    edges = tets[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]]
    sq_lengths = ((points[edges[..., 0]] - points[edges[..., 1]]) ** 2).sum(axis=(1, 2))
    return np.sign(volumes) * 12.0 * np.cbrt(3.0 * np.abs(volumes)) ** 2 / np.maximum(sq_lengths, 1e-300)


def quality_colors(quality: np.ndarray) -> np.ndarray:
    """RGB colors (N, 3) of tet qualities: red (bad) over yellow to green (good), magenta if inverted or flat."""
    quality = np.asarray(quality, dtype=np.float64).reshape(-1)
    stops = np.array([q for q, _ in QUALITY_COLOR_STOPS])
    rgb = np.array([c for _, c in QUALITY_COLOR_STOPS])
    colors = np.stack([np.interp(quality, stops, rgb[:, i]) for i in range(3)], axis=1)
    colors[quality <= 0] = INVERTED_TET_COLOR
    return colors


def edge_min_values(tets: np.ndarray, values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Min of a per tet value over the tets adjacent to each edge.

    Args:
        tets: Tet vertex indices, shape (T, 4).
        values: One value per tet, shape (T,).
        edges: Vertex index pairs, shape (E, 2). Edges without an adjacent tet get ``inf``.
    """
    num = int(max(tets.max(initial=0), edges.max(initial=0))) + 1
    tet_edges = np.sort(tets[:, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]], axis=2)
    keys, inverse = np.unique(tet_edges[..., 0] * num + tet_edges[..., 1], return_inverse=True)
    key_values = np.full(len(keys), np.inf)
    np.minimum.at(key_values, inverse.reshape(-1), np.repeat(values, 6))

    edges = np.sort(edges, axis=1)
    query = edges[:, 0] * num + edges[:, 1]
    index = np.minimum(np.searchsorted(keys, query), max(len(keys) - 1, 0))
    if len(keys) == 0:
        return np.full(len(edges), np.inf)
    return np.where(keys[index] == query, key_values[index], np.inf)


def _is_closed(triangles: np.ndarray) -> bool:
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(len(counts) > 0 and np.all(counts == 2))


def _sample_surface(points: np.ndarray, triangles: np.ndarray, num_samples: int, rng) -> np.ndarray:
    """Used vertices, triangle centers and area weighted random points of a triangle mesh."""
    corners = points[triangles]
    areas = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    samples = [points[np.unique(triangles)], corners.mean(axis=1)]
    if areas.sum() > 0:
        picked = corners[rng.choice(len(triangles), size=num_samples, p=areas / areas.sum())]
        r1 = np.sqrt(rng.random(num_samples))[:, None]
        r2 = rng.random(num_samples)[:, None]
        samples.append((1 - r1) * picked[:, 0] + r1 * (1 - r2) * picked[:, 1] + r1 * r2 * picked[:, 2])
    return np.vstack(samples)


def compute_tet_mesh_metrics(
    tet_points: np.ndarray,
    tet_indices: np.ndarray,
    input_points: np.ndarray,
    input_triangles: np.ndarray,
    num_samples: int = 20000,
    seed: int = 0,
    device: str = "cpu",
) -> TetMeshMetrics:
    """Computes the metrics of a tet mesh.

    Args:
        tet_points: Tet mesh vertices, shape (N, 3). Same frame and unit as ``input_points``.
        tet_indices: Tet vertex indices, shape (T, 4) or flat.
        input_points: Vertices of the input triangle mesh, shape (M, 3). Should be welded and consistently oriented
            (see :func:`tacex_uipc.utils.clean_tri_mesh`), otherwise it is reported as open.
        input_triangles: Triangles of the input mesh, shape (F, 3) or flat.
        num_samples: Random points per surface for the deviation, in addition to vertices and triangle centers.
        seed: Seed of the random samples.
        device: Warp device for the distance queries.
    """
    tet_points = np.asarray(tet_points, dtype=np.float64).reshape(-1, 3)
    tets = np.asarray(tet_indices, dtype=np.int64).reshape(-1, 4)
    input_points = np.asarray(input_points, dtype=np.float64).reshape(-1, 3)
    input_triangles = np.asarray(input_triangles, dtype=np.int64).reshape(-1, 3)
    if len(tets) == 0 or len(input_triangles) == 0:
        raise ValueError("Tet mesh and input mesh must not be empty.")

    # relative to the center, for the precision of the (single precision) distance queries
    center = input_points.mean(axis=0)
    tet_points = tet_points - center
    input_points = input_points - center

    volumes = tet_volumes(tet_points, tets)
    quality = tet_quality(tet_points, tets)
    surface = boundary_faces(tets)

    input_closed = _is_closed(input_triangles)
    input_volume = None
    if input_closed:
        a, b, c = (input_points[input_triangles[:, i]] for i in range(3))
        input_volume = float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)

    rng = np.random.default_rng(seed)
    to_tet = _query_surface(
        _sample_surface(input_points, input_triangles, num_samples, rng), tet_points, surface, device
    )[1]
    to_input = _query_surface(
        _sample_surface(tet_points, surface, num_samples, rng), input_points, input_triangles, device
    )[1]

    return TetMeshMetrics(
        num_points=len(tet_points),
        num_tets=len(tets),
        num_surface_triangles=len(surface),
        num_input_points=len(input_points),
        num_input_triangles=len(input_triangles),
        input_closed=input_closed,
        surface_closed=_is_closed(surface),
        volume=float(volumes.sum()),
        input_volume=input_volume,
        min_tet_volume=float(volumes.min()),
        mean_tet_volume=float(volumes.mean()),
        max_tet_volume=float(volumes.max()),
        num_inverted_tets=int((volumes <= 0).sum()),
        min_quality=float(quality.min()),
        mean_quality=float(quality.mean()),
        max_deviation_to_tet=float(to_tet.max()),
        mean_deviation_to_tet=float(to_tet.mean()),
        max_deviation_to_input=float(to_input.max()),
        mean_deviation_to_input=float(to_input.mean()),
    )
