"""Converts a Taxim ``gelmap.npy`` into a gelpad USD mesh for UIPC and vice versa.

    python scripts/tools/assets/convert_gelmap_usd.py to_usd gelmap.npy gelpad.usd --params params.json
    python scripts/tools/assets/convert_gelmap_usd.py to_gelmap gelpad.usd gelmap.npy --params params.json

Gel map: array (rows, cols) in calibration pixels, larger = farther from the camera.

Gelpad frame (as the TacEx GelSight Mini gelpads, in meters): the back face (attached to the sensor case) is at z = 0,
the camera looks along +z, image columns run along -x and image rows along -y. The gel map covers the camera view,
centered at the camera position; the rest of the gelpad continues the values of the view border.

``to_usd`` stores a structured tet mesh on the mesh prim (``tet_points``, ``tet_indices``, ``tet_surf_points``,
``tet_surf_indices``), which UIPC objects use with ``mesh_cfg=None``. The USD mesh is the surface of this tet mesh.

Needs only numpy and ``pxr``. Without a ``pxr`` installation, start Isaac Sim first (``--isaac``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("input", type=Path)
    common.add_argument("output", type=Path)
    common.add_argument("--params", type=Path, required=True, help="Taxim params.json (pixmm and resolution).")
    common.add_argument(
        "--view_mm", type=float, nargs=2, default=(20.288, 15.216), help="Camera view at the gel (width height)."
    )
    common.add_argument(
        "--view_center_mm", type=float, nargs=2, default=(-0.52, 0.74), help="Camera (x y) in the gelpad frame."
    )
    common.add_argument("--isaac", action="store_true", help="Launch Isaac Sim (headless) to get pxr.")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    to_usd = commands.add_parser("to_usd", parents=[common])
    to_usd.add_argument("--thickness_mm", type=float, default=4.0, help="Gel height at the highest point of the map.")
    to_usd.add_argument("--size_mm", type=float, nargs=2, default=(25.25, 20.75), help="Gelpad size along x and y.")
    to_usd.add_argument("--center_mm", type=float, nargs=2, default=(-0.25, 0.5), help="Gelpad center (x y).")
    to_usd.add_argument("--cell_mm", type=float, default=0.8, help="Target lateral edge length.")
    to_usd.add_argument("--layers", type=int, default=4, help="Number of tet layers over the thickness.")
    to_gelmap = commands.add_parser("to_gelmap", parents=[common])
    to_gelmap.add_argument("--prim", type=str, default=None, help="Mesh prim path. Default: the only mesh.")
    to_gelmap.add_argument(
        "--local", action="store_true", help="Use the points in the mesh frame (e.g. gelpad inside a robot USD)."
    )
    return parser


def pixel_centers(resolution: tuple[int, int], view_mm, center_mm) -> tuple[np.ndarray, np.ndarray]:
    """Gelpad frame x of every image column and y of every image row (both decreasing), in mm."""
    rows, cols = resolution
    x = center_mm[0] - ((np.arange(cols) + 0.5) / cols - 0.5) * view_mm[0]
    y = center_mm[1] - ((np.arange(rows) + 0.5) / rows - 0.5) * view_mm[1]
    return x, y


def sample_bilinear(image: np.ndarray, x_axis: np.ndarray, y_axis: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Values of ``image`` on the grid (y, x), clamped at the border. The image axes are decreasing."""
    along_x = np.stack([np.interp(x, x_axis[::-1], row[::-1]) for row in image])
    return np.stack([np.interp(y, y_axis[::-1], column[::-1]) for column in along_x.T], axis=1)


def structured_tet_mesh(x: np.ndarray, y: np.ndarray, top: np.ndarray, layers: int):
    """Tet mesh between z = 0 and z = top (len(y), len(x)). Every cell is split into 6 tets along its main diagonal."""
    nz, ny, nx = layers + 1, len(y), len(x)
    zz = np.linspace(0, 1, nz)[:, None, None] * top[None]
    yy, xx = np.meshgrid(y, x, indexing="ij")
    points = np.stack([np.broadcast_to(xx, zz.shape), np.broadcast_to(yy, zz.shape), zz], axis=-1).reshape(-1, 3)
    ids = np.arange(nz * ny * nx).reshape(nz, ny, nx)
    tets = []
    for order in permutations(range(3)):  # monotone paths from corner (0,0,0) to corner (1,1,1)
        corner = [0, 0, 0]  # offsets along (x, y, z)
        corners = []
        for step in (None, *order):
            if step is not None:
                corner[step] = 1
            i, j, k = corner
            corners.append(ids[k : k + nz - 1, j : j + ny - 1, i : i + nx - 1].ravel())
        tets.append(np.stack(corners, axis=1))
    tets = np.concatenate(tets)
    # positive volume
    negative = tet_volumes(points, tets) < 0
    tets[negative] = tets[negative][:, [0, 1, 3, 2]]
    return points, tets


def tet_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    p = points[tets]
    return np.linalg.det(p[:, 1:] - p[:, :1]) / 6.0


def surface_triangles(tets: np.ndarray) -> np.ndarray:
    """Boundary faces of positively oriented tets, with outward normals."""
    faces = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    return faces[counts[inverse.ravel()] == 1]


def to_usd(args, sensor: dict):
    from pxr import Sdf, Usd, UsdGeom, Vt

    resolution = (sensor["h"], sensor["w"])
    gel_map = np.load(args.input).astype(np.float64)
    if gel_map.shape != resolution:
        raise ValueError(f"Gel map has shape {gel_map.shape}, params.json expects {resolution}.")
    height = args.thickness_mm - (gel_map.max() - gel_map) * sensor["pixmm"]

    low = np.array(args.center_mm) - np.array(args.size_mm) / 2
    cells = np.ceil(np.array(args.size_mm) / args.cell_mm).astype(int)
    x, y = (np.linspace(low[i], low[i] + args.size_mm[i], cells[i] + 1) for i in range(2))
    top = sample_bilinear(height, *pixel_centers(resolution, args.view_mm, args.view_center_mm), x, y)
    if top.min() <= 0.1:
        raise ValueError(f"Gel is only {top.min():.3f} mm thick somewhere. Increase --thickness_mm.")

    points, tets = structured_tet_mesh(x, y, top, args.layers)
    points = (points / 1000.0).astype(np.float32)
    volumes = tet_volumes(points.astype(np.float64), tets)
    assert volumes.min() > 0, "inverted or flat tets"
    triangles = surface_triangles(tets)
    surf_ids, surf_triangles = np.unique(triangles, return_inverse=True)
    surf_triangles = surf_triangles.reshape(-1, 3)
    surf_points = points[surf_ids]

    stage = Usd.Stage.CreateNew(str(args.output))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Gelpad")
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Gelpad/mesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(surf_points))
    mesh.CreateFaceVertexCountsAttr([3] * len(surf_triangles))
    mesh.CreateFaceVertexIndicesAttr(surf_triangles.ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([surf_points.min(0), surf_points.max(0)])))
    for name, type_name, value in (
        ("tet_points", Sdf.ValueTypeNames.Vector3fArray, Vt.Vec3fArray.FromNumpy(points)),
        ("tet_indices", Sdf.ValueTypeNames.UIntArray, Vt.UIntArray(tets.ravel().tolist())),
        ("tet_surf_points", Sdf.ValueTypeNames.Vector3fArray, Vt.Vec3fArray.FromNumpy(surf_points)),
        ("tet_surf_indices", Sdf.ValueTypeNames.UIntArray, Vt.UIntArray(surf_triangles.ravel().tolist())),
    ):
        mesh.GetPrim().CreateAttribute(name, type_name, custom=True).Set(value)
    stage.GetRootLayer().Save()
    print(
        f"[RESULT] {args.output}: {len(points)} points, {len(tets)} tets, {len(surf_triangles)} surface triangles,"
        f" thickness {top.min():.3f}-{top.max():.3f} mm, min tet volume {volumes.min() * 1e9:.2e} mm^3"
    )


def mesh_triangles(args):
    """Points (in mm) and triangles of the mesh prim."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(args.input))
    if args.prim is not None:
        prims = [stage.GetPrimAtPath(args.prim)]
    else:
        prims = [p for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
    if len(prims) != 1 or not prims[0].IsA(UsdGeom.Mesh):
        raise ValueError(f"Select one mesh with --prim. Candidates: {[str(p.GetPath()) for p in prims]}")
    mesh = UsdGeom.Mesh(prims[0])
    points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
    if not args.local:
        transform = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prims[0]))
        points = points @ transform[:3, :3] + transform[3, :3]
    points *= UsdGeom.GetStageMetersPerUnit(stage) * 1000.0
    # fan triangulation of the faces
    indices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    triangles = [indices[[s, s + i, s + i + 1]] for s, n in zip(starts, counts) for i in range(1, n - 1)]
    return points, np.array(triangles)


def rasterize_top(points: np.ndarray, triangles: np.ndarray, x_axis: np.ndarray, y_axis: np.ndarray) -> np.ndarray:
    """Largest z of the mesh above every (y_axis, x_axis) position, -inf where there is no surface."""
    top = np.full((len(y_axis), len(x_axis)), -np.inf)
    x_rising, y_rising = x_axis[::-1], y_axis[::-1]
    eps = 1e-6
    for a, b, c in points[triangles]:
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-12:  # vertical triangle
            continue
        x_low, x_high = min(a[0], b[0], c[0]), max(a[0], b[0], c[0])
        y_low, y_high = min(a[1], b[1], c[1]), max(a[1], b[1], c[1])
        i0, i1 = np.searchsorted(x_rising, [x_low - eps, x_high + eps])
        j0, j1 = np.searchsorted(y_rising, [y_low - eps, y_high + eps])
        if i0 == i1 or j0 == j1:
            continue
        columns = len(x_axis) - 1 - np.arange(i0, i1)
        rows = len(y_axis) - 1 - np.arange(j0, j1)
        dx = x_axis[columns][None, :] - a[0]
        dy = y_axis[rows][:, None] - a[1]
        u = (dx * (c[1] - a[1]) - dy * (c[0] - a[0])) / det
        v = (dy * (b[0] - a[0]) - dx * (b[1] - a[1])) / det
        inside = (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
        z = np.where(inside, a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]), -np.inf)
        window = np.ix_(rows, columns)
        top[window] = np.maximum(top[window], z)
    return top


def to_gelmap(args, sensor: dict):
    resolution = (sensor["h"], sensor["w"])
    points, triangles = mesh_triangles(args)
    top = rasterize_top(points, triangles, *pixel_centers(resolution, args.view_mm, args.view_center_mm))
    missing = int(np.sum(~np.isfinite(top)))
    if missing:
        raise ValueError(
            f"The mesh does not cover {missing} of {top.size} pixels (mesh bounds in mm: {points.min(0).round(3)} to"
            f" {points.max(0).round(3)}). Check --view_mm, --view_center_mm, --local and the units of the USD."
        )
    height = top - points[:, 2].min()  # above the back face
    np.save(args.output, (height / sensor["pixmm"]).astype(np.float32))
    print(f"[RESULT] {args.output}: shape {height.shape}, gel height in view {height.min():.3f}-{height.max():.3f} mm")


def main():
    args = build_parser().parse_args()
    simulation_app = None
    if args.isaac:
        from isaaclab.app import launch_simulation

        simulation = contextlib.ExitStack()
        simulation.enter_context(launch_simulation(None, {"headless": True}))
        import omni.kit.app

        simulation_app = omni.kit.app.get_app()
    sensor = json.loads(args.params.read_text())["sensor"]
    {"to_usd": to_usd, "to_gelmap": to_gelmap}[args.command](args, sensor)
    if simulation_app is not None:
        simulation.close()


if __name__ == "__main__":
    main()
