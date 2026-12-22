"""Precomputes tet meshes for ``tactile_test_shapes`` and stores them in the USD files.

The data is stored on the mesh prim (``tet_points``, ``tet_indices``, ``tet_surf_points``, ``tet_surf_indices``, in the
local frame of the mesh) and is used by UIPC objects with ``mesh_cfg=None``.

    python scripts/tools/assets/precompute_tactile_test_shapes_tet.py [--dry_run]
"""

import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--epsilon_r", type=float, default=0.002, help="Surface envelope, relative to the bbox diagonal.")
parser.add_argument("--edge_length_r", type=float, default=0.2, help="Target edge length, relative to bbox diagonal.")
parser.add_argument("--max_deviation", type=float, default=0.06, help="Max allowed surface deviation in mm.")
parser.add_argument("--shapes", type=str, nargs="*", default=None, help="Names or prefixes. Default: all.")
parser.add_argument("--dry_run", action="store_true", help="Only compute and report, don't modify the files.")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.enable_cameras = True  # loads omni.ui, which tacex_uipc imports
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))

"""Rest everything follows."""

import numpy as np
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, Vt

from tacex_assets import TACEX_ASSETS_DATA_DIR
from tacex_uipc.utils import (
    MeshGenerator,
    TetMeshCfg,
    TriMeshCleanupCfg,
    clean_tri_mesh,
    compute_tet_mesh_metrics,
)

SHAPES_DIR = Path(TACEX_ASSETS_DATA_DIR) / "Props" / "tactile_test_shapes"


def process(path: Path):
    stage = Usd.Stage.Open(str(path))
    # `/FlatGrid` is a referenced ground plane which is not part of the shape
    meshes = [
        p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and not str(p.GetPath()).startswith("/FlatGrid")
    ]
    assert len(meshes) == 1, f"expected one mesh, found {len(meshes)}"
    prim = meshes[0]
    mesh = UsdGeom.Mesh(prim)

    # one generator per mesh: reusing the fTetWild tetrahedralizer for a second mesh hangs
    mesh_gen = MeshGenerator(TetMeshCfg(epsilon_r=args_cli.epsilon_r, edge_length_r=args_cli.edge_length_r))
    tet_points, tet_indices, surf_points, surf_indices = mesh_gen.generate_tet_mesh_for_prim(mesh)
    # check the data as it is stored, i.e. in single precision
    tet_points = np.array(tet_points, dtype=np.float32)
    surf_points = np.array(surf_points, dtype=np.float32)
    tets = np.array(tet_indices, dtype=np.int64).reshape(-1, 4)
    surf_tris = np.array(surf_indices, dtype=np.int64).reshape(-1, 3)

    # in mm (the shapes are authored in mm, the mesh prim scales them to meters)
    original_points, original_triangles, _ = clean_tri_mesh(
        np.array(mesh.GetPointsAttr().Get()),
        np.array(mesh.GetFaceVertexIndicesAttr().Get()),
        TriMeshCleanupCfg(fill_holes=False),
    )
    metrics = compute_tet_mesh_metrics(tet_points, tets, original_points, original_triangles)
    assert metrics.num_inverted_tets == 0, "inverted or flat tets"
    assert len(np.unique(tets)) == len(tet_points), "unused tet points"
    assert metrics.surface_closed and metrics.input_closed, "surface of the tet mesh or the shape is not closed"
    print(
        f"[RESULT] {path.stem:24s} points {metrics.num_points:5d}, tets {metrics.num_tets:5d}, volume"
        f" {100 * metrics.volume_ratio:6.2f}%, min tet volume {metrics.min_tet_volume:.1e} mm^3, max deviation"
        f" {metrics.max_deviation_to_tet:.3f} / {metrics.max_deviation_to_input:.3f} mm",
        flush=True,
    )
    assert metrics.max_deviation <= args_cli.max_deviation, "surface deviation too large"
    assert abs(metrics.volume_ratio - 1.0) < 0.01, "volume differs"
    if args_cli.dry_run:
        return

    for name, type_name, value in (
        ("tet_points", Sdf.ValueTypeNames.Vector3fArray, Vt.Vec3fArray.FromNumpy(tet_points)),
        ("tet_indices", Sdf.ValueTypeNames.UIntArray, Vt.UIntArray(tets.reshape(-1).tolist())),
        ("tet_surf_points", Sdf.ValueTypeNames.Vector3fArray, Vt.Vec3fArray.FromNumpy(surf_points)),
        ("tet_surf_indices", Sdf.ValueTypeNames.UIntArray, Vt.UIntArray(surf_tris.reshape(-1).tolist())),
    ):
        prim.CreateAttribute(name, type_name, custom=True).Set(value)
    stage.GetRootLayer().Save()


def main():
    paths = sorted(SHAPES_DIR.glob("*.usd"))
    if args_cli.shapes is not None:
        paths = [p for p in paths if p.stem.startswith(tuple(args_cli.shapes))]
    failed = []
    for path in paths:
        try:
            process(path)
        except AssertionError as e:
            failed.append(path.stem)
            print(f"[RESULT] {path.stem} FAILED: {e}", flush=True)
    print(f"[RESULT] done, {len(paths) - len(failed)}/{len(paths)} ok, failed: {failed}", flush=True)


if __name__ == "__main__":
    main()
    simulation.close()
