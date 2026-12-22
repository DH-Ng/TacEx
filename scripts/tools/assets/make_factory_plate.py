# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Generate the plate of the grasped ``TacEx-Assembly-*`` tasks: the STL to print and the USD for the simulation.

A 150 x 150 x 12.7 mm plate with a 6 x 6 grid of M6 holes at 25 mm and a pocket for an M6 nut under each of them.
The hole in the centre has a counterbore on the underside, for a screw from below.

.. code-block:: bash

    uv run --with manifold3d python scripts/tools/assets/make_factory_plate.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from manifold3d import CrossSection, JoinType, Manifold
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

# all lengths in mm
SIZE = 150.0
THICKNESS = 12.7
CORNER_RADIUS = 5.0
PITCH = 25.0
HOLES_PER_SIDE = 6
HOLE_DIAMETER = 6.6
NUT_WIDTH = 10.2
"""Across the flats, an M6 nut (10 mm) with clearance."""
NUT_DEPTH = 5.5
HEAD_DIAMETER = 11.5
HEAD_DEPTH = 6.5
"""Counterbore of the centre hole, for an M6 socket head."""

OUTPUT = Path(__file__).parents[3] / "source/tacex_assets/tacex_assets/data/Props/factory_plate_150mm"


def make_plate() -> Manifold:
    """The plate with its underside on z = 0 and centred in x and y."""
    inner = SIZE - 2 * CORNER_RADIUS
    outline = CrossSection.square((inner, inner), center=True).offset(CORNER_RADIUS, JoinType.Round, 2.0, 64)
    plate = outline.extrude(THICKNESS)

    # longer than the plate, so that the cuts leave no skin on the faces
    hole = Manifold.cylinder(THICKNESS + 2.0, HOLE_DIAMETER / 2, quality=64).translate((0, 0, -1.0))
    nut = Manifold.cylinder(NUT_DEPTH + 1.0, NUT_WIDTH / 2 / math.cos(math.pi / 6), quality=6)
    head = Manifold.cylinder(HEAD_DEPTH + 1.0, HEAD_DIAMETER / 2, quality=64)

    positions = [PITCH * (i - (HOLES_PER_SIDE - 1) / 2) for i in range(HOLES_PER_SIDE)]
    for x in positions:
        for y in positions:
            plate -= hole.translate((x, y, 0)) + nut.translate((x, y, -1.0))
    return plate - (hole + head.translate((0, 0, -1.0)))


def write_stl(path: Path, triangles: np.ndarray) -> None:
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    data = np.zeros(len(triangles), dtype=[("normal", "<3f4"), ("vertices", "<9f4"), ("attribute", "<u2")])
    data["normal"] = normals
    data["vertices"] = triangles.reshape(-1, 9)
    path.write_bytes(bytes(80) + len(triangles).to_bytes(4, "little") + data.tobytes())


def write_usd(path: Path, points: np.ndarray, faces: np.ndarray) -> None:
    """Rigid body in metres with its origin in the centre of the top face.

    It collides as a box: the parts cover the holes they are screwed to and nothing reaches into the others.
    """
    # own vertices per face, the Newton viewer would smear the edges otherwise
    points = (points[faces.reshape(-1)] - (0.0, 0.0, THICKNESS)) / 1000.0
    faces = np.arange(len(points)).reshape(-1, 3)
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Plate").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)

    mesh = UsdGeom.Mesh.Define(stage, "/Plate/visual")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.reshape(-1).astype(np.int32)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.25, 0.28)])
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(0).tolist()), Gf.Vec3f(*points.max(0).tolist())])

    size = (SIZE / 1000.0, SIZE / 1000.0, THICKNESS / 1000.0)
    box = UsdGeom.Cube.Define(stage, "/Plate/collision")
    box.CreateSizeAttr(1.0)
    box.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -size[2] / 2))
    box.AddScaleOp().Set(Gf.Vec3f(*size))
    box.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    stage.Save()


def main() -> None:
    plate = make_plate()
    mesh = plate.to_mesh()
    points = np.asarray(mesh.vert_properties, dtype=float)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=int)
    write_stl(OUTPUT.with_suffix(".stl"), points[faces])
    write_usd(OUTPUT.with_suffix(".usd"), points, faces)
    print(f"status {plate.status()}, genus {plate.genus()}, volume {plate.volume() / 1000:.1f} cm^3")
    print(f"bounds {points.min(0).round(2)} {points.max(0).round(2)}, {len(faces)} triangles -> {OUTPUT}.stl/.usd")


if __name__ == "__main__":
    main()
