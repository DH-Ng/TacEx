"""Demo of the deformation vis material: a deforming cube, colored by the displacement of its vertices.

Run this script inside the Isaac Sim script editor, then press play.
"""

from __future__ import annotations

import math
import numpy as np
import time

import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, UsdGeom

from tacex_uipc.utils import DebugDraw
from tacex_uipc.utils.create_deformation_vis_material import (
    add_deform_primvar,
    assign_material_to_mesh_with_usd,
    create_deform_vis_material,
)

# --- Helper methods for testing the material ---

# omniverse callbacks
_update_sub = None
_deform_sub = None


def create_cube(mesh_path="/World/CubeSurface"):
    # --- Cube vertices (unit cube) ---
    vertices = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (1.0, 1.0, 0.0),  # 2
        (0.0, 1.0, 0.0),  # 3
        (0.0, 0.0, 1.0),  # 4
        (1.0, 0.0, 1.0),  # 5
        (1.0, 1.0, 1.0),  # 6
        (0.0, 1.0, 1.0),  # 7
    ]

    # --- Tetrahedralization of the cube (5 tets) ---
    tets = [(0, 1, 3, 4), (1, 2, 3, 6), (1, 3, 4, 6), (1, 4, 5, 6), (3, 4, 6, 7)]

    # Helper: build outer surface triangles by collecting all faces and removing internal ones
    from collections import Counter

    # Collect face occurrences
    face_counts = Counter()
    face_map = {}  # map sorted face -> original winding (we'll pick one)
    for tet in tets:
        # original oriented faces for visualization (consistent winding)
        a, b, c, d = tet
        oriented_faces = [(a, b, c), (a, d, b), (b, d, c), (c, d, a)]
        for of in oriented_faces:
            key = tuple(sorted(of))
            face_counts[key] += 1
            # store the oriented version (last wins) for the key
            face_map[key] = of

    # Keep only boundary faces (count == 1)
    boundary_faces = [face_map[k] for k, v in face_counts.items() if v == 1]

    import omni.usd

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage available. Open a stage in Isaac Sim first.")

    # Create mesh prim for boundary surface
    mesh_path = Sdf.Path(mesh_path)
    mesh = UsdGeom.Mesh.Define(stage, mesh_path)

    # Points
    points = [Gf.Vec3f(x, y, z) for (x, y, z) in vertices]
    mesh.GetPointsAttr().Set(points)

    # Build face topology (triangles)
    faceVertexCounts = [3] * len(boundary_faces)
    faceVertexIndices = []
    for tri in boundary_faces:
        for vi in tri:
            faceVertexIndices.append(int(vi))
    mesh.GetFaceVertexCountsAttr().Set(faceVertexCounts)
    mesh.GetFaceVertexIndicesAttr().Set(faceVertexIndices)

    return mesh


def start_deformation_updater(mesh: UsdGeom.Mesh, primvar_name="deformValue"):
    global _update_sub
    prim = mesh.GetPrim()

    # for testing purposes we use custom restPoints attribute
    rest_pts = np.array(prim.GetAttribute("debug:restPoints").Get())
    if rest_pts is None:
        raise RuntimeError("Rest positions not found; call prepare_deform_primvar first")

    draw = DebugDraw(f"/Visuals/DeformationUpdater{str(mesh.GetPath()).replace('/', '_')}")

    def _tick(event):
        if not omni.timeline.get_timeline_interface().is_playing():
            return

        dt = getattr(event, "dt", None) or getattr(event, "deltaSeconds", None) or 1.0 / 60.0
        cur_pts = np.array(mesh.GetPointsAttr().Get())
        if cur_pts is None or len(cur_pts) != len(rest_pts):
            return
        # compute magnitudes
        # residuals, mags, rest_points_aligned = compute_residuals_and_magnitudes(rest_pts, cur_pts)

        mags = np.linalg.norm(cur_pts - rest_pts, axis=1)

        # # normalize to [0,1]
        # mags_min = np.min(mags)
        # mags_max = np.max(mags)
        # if mags_max == mags_min:
        #     mags = np.zeros_like(mags)
        # else:
        #     mags = (mags - mags_min) / (mags_max - mags_min)

        # write into primvar
        # prim.GetAttribute(f"primvars:{primvar_name}").Set(mags)
        # mags = [1, 1, 1, 1, 0, 0, 0, 0]
        UsdGeom.PrimvarsAPI(mesh).GetPrimvar(f"{primvar_name}").Set(mags)
        # print("test ", UsdGeom.PrimvarsAPI(mesh).GetPrimvar(f"{primvar_name}").Get())

        # draw current mesh points
        center = np.mean(cur_pts, axis=0, keepdims=True)
        sizes = np.r_[np.full(len(cur_pts), draw.point_radius), 2 * draw.point_radius]  # center drawn bigger
        draw.set_points(np.vstack([cur_pts, center]), colors=(0.0, 1.0, 0.0), sizes=sizes)

        # # draw the transformed rest point pos
        # # rest_points_aligned = rest_pts
        # draw.draw_points(
        #     rest_points_aligned,
        #     [(255, 0, 255, 0.5)] * rest_points_aligned.shape[0],
        #     [30] * rest_points_aligned.shape[0],
        # )
        # draw.draw_points([np.mean(rest_points_aligned, axis=0)], [(255, 0, 255, 1.0, 0)], [30])

    # subscribe to app update
    if _update_sub is not None:
        _update_sub.cancel()
    app = omni.kit.app.get_app()
    _update_sub = app.get_update_event_stream().create_subscription_to_push(lambda event: _tick(event))


def start_sine_deformation(
    mesh: UsdGeom.Mesh, amplitude=0.95, frequency=0.1, axis=(0.0, 0.0, 1.0), primvar_name="deformValue"
):
    """
    Apply a time-varying sine displacement to mesh points.
    - amplitude: peak displacement
    - frequency: Hz
    - axis: displacement direction (tuple length 3)
    Requires:
      - mesh has attribute "debug:restPoints" (set by add_deform_primvar)
      - start_deformation_updater(mesh, primvar_name) has been called (or call it here)
    """
    global _deform_sub
    prim = mesh.GetPrim()
    rest_pts = prim.GetAttribute("debug:restPoints").Get()
    if rest_pts is None:
        raise RuntimeError("Rest positions not found; call add_deform_primvar(mesh) first")

    axis_vec = Gf.Vec3f(axis[0], axis[1], axis[2])
    if axis_vec.GetLength() == 0:
        axis_vec = Gf.Vec3f(0.0, 0.0, 1.0)
    axis_vec.Normalize()

    # ensure deformation primvar updater is running
    try:
        start_deformation_updater(mesh, primvar_name=primvar_name)
    except Exception:
        pass

    start_time = time.time()

    def _tick(event):
        if not omni.timeline.get_timeline_interface().is_playing():
            return

        # compute elapsed time
        t = time.time() - start_time
        cur_pts = mesh.GetPointsAttr().Get()
        if cur_pts is None:
            return
        # Create displaced points
        displaced = []
        for i, rest in enumerate(rest_pts):
            newp = rest
            # move first 4 points:
            if i < 4:
                offset = amplitude * math.sin(2.0 * math.pi * frequency * t)
                newp += axis_vec * offset

            displaced.append(newp)
        # write new points to mesh
        # note: the deformation updater will read current points and update primvar deformValue
        mesh.GetPointsAttr().Set(displaced)

    # unsubscribe previous
    if _deform_sub is not None:
        _deform_sub.cancel()
    app = omni.kit.app.get_app()
    # subscribe to update event stream
    _deform_sub = app.get_update_event_stream().create_subscription_to_push(_tick)
    return _deform_sub


if __name__ == "__main__":
    # Example usage:

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage available. Open a stage in Isaac Sim first.")

    mesh_path = "/World/MeshExample"
    mesh_prim = stage.GetPrimAtPath(mesh_path)
    if not mesh_prim.IsValid():
        mesh = create_cube(mesh_path=mesh_path)
    else:
        mesh = UsdGeom.Mesh(mesh_prim)

    # store rest positions on the mesh prim (as a custom attribute) for visualizing vertex displacements
    points = mesh.GetPointsAttr().Get()
    mesh.GetPrim().CreateAttribute("debug:restPoints", Sdf.ValueTypeNames.Point3fArray).Set(points)

    # ensure per-vertex primvar exists and rest points are stored
    primvar = add_deform_primvar(mesh, primvar_name="deformValue")
    if primvar is None:
        print("Primvar creation failed.")

    mat = create_deform_vis_material(
        mat_path="/World/Materials/DeformVisMat",
        primvar_name="deformValue",
    )
    assign_material_to_mesh_with_usd(mesh, material=mat)

    # Test the material by deforming mesh and updating the deformValue primvar
    start_deformation_updater(mesh)
    start_sine_deformation(mesh)
