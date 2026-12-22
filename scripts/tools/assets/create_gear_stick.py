"""Adds a grasp stick to the Factory medium gear: a USD for the simulation and an STL for 3D printing.

The stick is a cylinder with two flats for the gelpads. Gear and stick together are 50 mm long, like the Factory 8 mm peg.
Needs ``manifold3d`` for the union of the STL (``pip install manifold3d``).

    python scripts/tools/assets/create_gear_stick.py
"""

import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

SOURCE_URL = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory/"
    "factory_gear_medium.usd"
)
OUT_DIR = Path(__file__).parents[3] / "source/tacex_assets/tacex_assets/data/Props/factory_gear_medium_stick"

# all in the frame of the gear [m]: its axis is off the origin, it spans z from 5 to 30 mm
AXIS_X = 0.02025
BOTTOM_Z, HUB_TOP_Z = 0.005, 0.030
LENGTH = 0.050
RADIUS = 0.010
FLAT_HALF_WIDTH = 0.008  # the fingers close along y


def stick(bottom: float) -> trimesh.Trimesh:
    angle = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
    x = RADIUS * np.cos(angle) + AXIS_X
    y = np.clip(RADIUS * np.sin(angle), -FLAT_HALF_WIDTH, FLAT_HALF_WIDTH)
    top = BOTTOM_Z + LENGTH
    points = np.concatenate([np.stack([x, y, np.full_like(x, z)], axis=1) for z in (bottom, top)])
    return trimesh.convex.convex_hull(points)


def define_mesh(stage: Usd.Stage, path: str, mesh: trimesh.Trimesh) -> UsdGeom.Mesh:
    # own vertices per face, so that the edges are drawn sharp
    points = mesh.vertices[mesh.faces].reshape(-1, 3)
    prim = UsdGeom.Mesh.Define(stage, path)
    prim.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    prim.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    prim.CreateFaceVertexIndicesAttr(list(range(len(points))))
    prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    return prim


with tempfile.TemporaryDirectory() as tmp:
    source = Path(tmp) / "factory_gear_medium.usd"
    urllib.request.urlretrieve(SOURCE_URL, source)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    usd_path = OUT_DIR / "factory_gear_medium_stick.usd"
    Usd.Stage.Open(str(source)).Flatten().Export(str(usd_path))

stage = Usd.Stage.Open(str(usd_path))
body = "/factory_gear_medium/factory_gear_medium"
material = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(f"{body}/visuals")).GetDirectBinding().GetMaterial()

visual = define_mesh(stage, f"{body}/visuals_stick", stick(HUB_TOP_Z))
UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)
collision = define_mesh(stage, f"{body}/collisions_stick", stick(HUB_TOP_Z))
collision.CreatePurposeAttr(UsdGeom.Tokens.guide)
UsdPhysics.CollisionAPI.Apply(collision.GetPrim())
UsdPhysics.MeshCollisionAPI.Apply(collision.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
stage.GetRootLayer().Save()

# STL in mm, one solid, standing on its teeth on the print bed
gear_prim = UsdGeom.Mesh(stage.GetPrimAtPath(f"{body}/collisions"))
gear = trimesh.Trimesh(
    np.array(gear_prim.GetPointsAttr().Get()),
    np.array(gear_prim.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
)
gear.merge_vertices()
solid = trimesh.boolean.union([gear, stick(HUB_TOP_Z - 0.0001)], engine="manifold")
solid.apply_translation((-AXIS_X, 0.0, -BOTTOM_Z))
solid.apply_scale(1000.0)
assert solid.is_watertight
solid.export(OUT_DIR / "factory_gear_medium_stick.stl")
print("size [mm]:", solid.extents.round(2))
