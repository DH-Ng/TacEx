"""Precomputes the tet mesh of the GelSight Mini gelpads of the UIPC Franka gripper and stores it in the USD file.

Both gelpads have the same mesh (local frame), so it is meshed once and stored on both mesh prims (``tet_points``,
``tet_indices``, ``tet_surf_points``, ``tet_surf_indices``), which UIPC objects with ``mesh_cfg=None`` use. Without it,
each gelpad is meshed at every start with the default ``TetMeshCfg()``, which is also used here.

    python scripts/tools/assets/precompute_gelpad_tet.py [--dry_run]
"""

import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--usd", default=None, help="Default: Robots/Franka/GelSight_Mini/Gripper/uipc_gelpads.usd.")
parser.add_argument("--prims", nargs="+", default=["/panda/gsmini_gelpad_left/mesh", "/panda/gsmini_gelpad_right/mesh"])
parser.add_argument("--dry_run", action="store_true", help="Only compute and report, don't modify the file.")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.enable_cameras = True  # loads omni.ui, which tacex_uipc imports
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))

"""Rest everything follows."""

import numpy as np

from pxr import Sdf, Usd, UsdGeom, Vt

from tacex_assets import TACEX_ASSETS_DATA_DIR
from tacex_uipc.utils import MeshGenerator, TetMeshCfg, compute_tet_mesh_metrics


def main():
    path = args_cli.usd or f"{TACEX_ASSETS_DATA_DIR}/Robots/Franka/GelSight_Mini/Gripper/uipc_gelpads.usd"
    stage = Usd.Stage.Open(path)
    prims = [stage.GetPrimAtPath(p) for p in args_cli.prims]
    for path_str, prim in zip(args_cli.prims, prims):
        assert prim.IsValid() and prim.IsA(UsdGeom.Mesh), f"no mesh at {path_str}"
    # the data is stored in the local frame of the mesh, so all meshes need the same points and topology
    meshes = [UsdGeom.Mesh(p) for p in prims]
    ref_points = np.array(meshes[0].GetPointsAttr().Get())
    ref_faces = np.array(meshes[0].GetFaceVertexIndicesAttr().Get())
    for mesh in meshes[1:]:
        assert np.array_equal(np.array(mesh.GetPointsAttr().Get()), ref_points), "meshes differ (points)"
        assert np.array_equal(np.array(mesh.GetFaceVertexIndicesAttr().Get()), ref_faces), "meshes differ (faces)"

    mesh_gen = MeshGenerator(TetMeshCfg())
    tet_points, tet_indices, surf_points, surf_indices = mesh_gen.generate_tet_mesh_for_prim(meshes[0])
    # check the data as it is stored, i.e. in single precision
    tet_points = np.array(tet_points, dtype=np.float32)
    surf_points = np.array(surf_points, dtype=np.float32)
    tets = np.array(tet_indices, dtype=np.int64).reshape(-1, 4)
    surf_tris = np.array(surf_indices, dtype=np.int64).reshape(-1, 3)

    metrics = compute_tet_mesh_metrics(tet_points, tets, ref_points, ref_faces.reshape(-1, 3))
    volume = "n/a (open input)" if metrics.volume_ratio is None else f"{100 * metrics.volume_ratio:.2f}%"
    print(
        f"[RESULT] points {metrics.num_points}, tets {metrics.num_tets}, inverted {metrics.num_inverted_tets}, volume"
        f" {volume}, max deviation {metrics.max_deviation:.2e} (mesh units)",
        flush=True,
    )
    assert metrics.num_inverted_tets == 0, "inverted or flat tets"
    assert len(np.unique(tets)) == len(tet_points), "unused tet points"
    if args_cli.dry_run:
        return

    for prim in prims:
        for name, type_name, value in (
            ("tet_points", Sdf.ValueTypeNames.Vector3fArray, Vt.Vec3fArray.FromNumpy(tet_points)),
            ("tet_indices", Sdf.ValueTypeNames.UIntArray, Vt.UIntArray(tets.reshape(-1).tolist())),
            ("tet_surf_points", Sdf.ValueTypeNames.Vector3fArray, Vt.Vec3fArray.FromNumpy(surf_points)),
            ("tet_surf_indices", Sdf.ValueTypeNames.UIntArray, Vt.UIntArray(surf_tris.reshape(-1).tolist())),
        ):
            prim.CreateAttribute(name, type_name, custom=True).Set(value)
    stage.GetRootLayer().Save()
    print(f"[RESULT] saved to {path} for {args_cli.prims}", flush=True)


if __name__ == "__main__":
    main()
    simulation.close()
