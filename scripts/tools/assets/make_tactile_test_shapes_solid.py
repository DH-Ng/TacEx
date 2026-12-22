"""Welds the meshes of ``tactile_test_shapes`` and fills the cavity under their base plates, in place.

The STL based assets are unwelded triangle soups, and most base plates are thin shells which are open from below. Both
lead to bad tet meshes. The outer surface is kept as it is.

Only needs ``pxr`` and ``trimesh`` (no Isaac Sim app). ``pxr`` from the Isaac Sim pip package is found with:

    E=<conda env>
    L=$(ls -d $E/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-*)
    PYTHONPATH=$L LD_LIBRARY_PATH=$E/lib:$L/bin $E/bin/python scripts/tools/assets/make_tactile_test_shapes_solid.py [--dry_run]
"""

import argparse
import importlib.util
import pathlib
import sys

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, Vt

_REPO = pathlib.Path(__file__).resolve().parents[3]
_SHAPES_DIR = _REPO / "source/tacex_assets/tacex_assets/data/Props/tactile_test_shapes"

# load the module directly: importing the `tacex_uipc` package pulls in Isaac Sim
_spec = importlib.util.spec_from_file_location(
    "tri_mesh_cleanup", _REPO / "source/tacex_uipc/tacex_uipc/utils/tri_mesh_cleanup.py"
)
tmc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tmc
_spec.loader.exec_module(tmc)


def make_solid(points: np.ndarray, tris: np.ndarray) -> trimesh.Trimesh:
    """Removes the cavity of a base plate whose bottom lies in the plane z = z_min, and closes the bottom again."""
    z_min = points[:, 2].min()
    xy_min, xy_max = points[:, :2].min(axis=0), points[:, :2].max(axis=0)

    bottom = np.all(np.abs(points[tris, 2] - z_min) < 1e-4, axis=1)
    open_mesh = trimesh.Trimesh(points, tris[~bottom], process=False)
    components = trimesh.graph.connected_components(open_mesh.face_adjacency, nodes=np.arange(len(open_mesh.faces)))

    # the outer skin is the part which reaches the corners of the base plate
    def reaches_border(faces):
        p = points[np.unique(open_mesh.faces[faces]), :2]
        return np.allclose(p.min(axis=0), xy_min, atol=1e-4) and np.allclose(p.max(axis=0), xy_max, atol=1e-4)

    outer = [c for c in components if reaches_border(c)]
    assert len(outer) == 1, f"expected one outer skin, found {len(outer)}"
    faces = open_mesh.faces[outer[0]]

    # boundary edges (used by one face only), in the orientation of their face
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    boundary = edges[counts[inverse.reshape(-1)] == 1]
    assert np.allclose(points[boundary, 2], z_min, atol=1e-4), "outer skin is open above the bottom"

    # triangle fan to the center of the (convex) square outline
    center = len(points)
    points = np.vstack([points, [*(0.5 * (xy_min + xy_max)), z_min]])
    cap = np.column_stack([boundary[:, 1], boundary[:, 0], np.full(len(boundary), center)])

    solid = trimesh.Trimesh(points, np.vstack([faces, cap]), process=False)
    solid.remove_unreferenced_vertices()
    return solid


def check(solid: trimesh.Trimesh, original: trimesh.Trimesh):
    assert solid.is_watertight and solid.is_volume, "not a closed solid"
    assert np.allclose(solid.bounds, original.bounds, atol=1e-4), "bounds changed"
    assert solid.volume >= original.volume - 1e-3, "volume got smaller"
    # seen from below, the first surface has to be the bottom (no cavity opening)
    lo, hi = solid.bounds
    grid = [np.linspace(lo[i] + 0.23, hi[i] - 0.31, 16) for i in range(2)]
    origins = np.array([[x, y, lo[2] - 1.0] for x in grid[0] for y in grid[1]])
    hits, rays, _ = solid.ray.intersects_location(origins, np.tile([0.0, 0.0, 1.0], (len(origins), 1)))
    first = np.full(len(origins), np.inf)
    np.minimum.at(first, rays, hits[:, 2])
    assert np.allclose(first, lo[2], atol=1e-4), "bottom is still open"


def process(path: pathlib.Path, dry_run: bool):
    stage = Usd.Stage.Open(str(path))
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    assert len(meshes) == 1, f"expected one mesh, found {len(meshes)}"
    prim = meshes[0]
    mesh = UsdGeom.Mesh(prim)
    assert set(mesh.GetFaceVertexCountsAttr().Get()) == {3}, "expected a triangle mesh"
    points_in = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
    tris_in = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)

    points, tris, _ = tmc.clean_tri_mesh(points_in, tris_in)
    original = trimesh.Trimesh(points, tris, process=False)
    solid = make_solid(points, np.array(tris, dtype=np.int64))
    check(solid, original)
    print(
        f"{path.stem:24s} vertices {len(points_in):5d} -> {len(solid.vertices):4d}, faces {len(tris_in):5d} ->"
        f" {len(solid.faces):4d}, volume {original.volume:6.0f} -> {solid.volume:6.0f} mm^3"
    )
    if dry_run:
        return

    new_points = np.array(solid.vertices, dtype=np.float32)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(new_points))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(solid.faces)))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(solid.faces.reshape(-1).astype(np.int32)))
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array(solid.bounds, dtype=np.float32)))
    # flat shading: the same face normal for all 3 corners
    normals = np.repeat(solid.face_normals.astype(np.float32), 3, axis=0)
    mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    # precomputed tet meshes belong to the old surface
    for name in ("tet_points", "tet_indices", "tet_surf_points", "tet_surf_indices"):
        if prim.HasAttribute(name):
            prim.RemoveProperty(name)
    stage.GetRootLayer().Save()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shapes_dir", type=pathlib.Path, default=_SHAPES_DIR)
    parser.add_argument("--dry_run", action="store_true", help="Only check and report, don't modify the files.")
    args = parser.parse_args()
    for path in sorted(args.shapes_dir.glob("*.usd")):
        process(path, args.dry_run)


if __name__ == "__main__":
    main()
