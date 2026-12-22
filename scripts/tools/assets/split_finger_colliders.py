"""Replaces the single convex hull collider of each GelSight Mini finger with several convex pieces.

One hull around the whole finger also fills the space between the cable protector and the finger tip, which is free on the
real finger. Edits the gripper USDs in place, running it again does nothing.

    python scripts/tools/assets/split_finger_colliders.py
"""

from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull

GRIPPER_DIR = Path(__file__).parents[3] / "source/tacex_assets/tacex_assets/data/Robots/Franka/GelSight_Mini/Gripper"
USDS = ("physx_rigid_gelpads_flattened.usd", "physx_rigid_gelpads.usd", "uipc_gelpads.usd")

# boxes in the frame of the finger mesh [m]: (axis -> (min, max)). The protector is the part with |x| > 15 mm.
_W = 0.015
PIECES = {
    "mount": {0: (-_W, _W), 2: (-1.0, 0.0234)},
    "bend": {0: (-_W, _W), 2: (0.0234, 0.045)},
    "neck": {0: (-_W, _W), 2: (0.045, 0.0625)},
    "head": {0: (-_W, _W), 2: (0.0625, 1.0)},
}
PROTECTOR = {"left": {0: (-1.0, -_W)}, "right": {0: (_W, 1.0)}}


def _clip(polygon: list, axis: int, limit: float, sign: float) -> list:
    """Part of the polygon with ``sign * (p[axis] - limit) <= 0``."""
    out = []
    for i, p in enumerate(polygon):
        q = polygon[(i + 1) % len(polygon)]
        dp, dq = sign * (p[axis] - limit), sign * (q[axis] - limit)
        if dp <= 1e-7:
            out.append(p)
        if (dp < -1e-7 and dq > 1e-7) or (dp > 1e-7 and dq < -1e-7):
            out.append(p + (q - p) * dp / (dp - dq))
    return out


def _piece_hull(triangles: np.ndarray, box: dict) -> tuple[np.ndarray, np.ndarray]:
    points = []
    for triangle in triangles:
        polygon = list(triangle)
        for axis, (low, high) in box.items():
            polygon = _clip(polygon, axis, low, -1.0)
            polygon = _clip(polygon, axis, high, 1.0)
        points += polygon
    points = np.unique(np.round(np.array(points), 7), axis=0)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    # outward winding
    for i, face in enumerate(faces):
        a, b, c = points[face]
        if np.dot(np.cross(b - a, c - a), hull.equations[i, :3]) < 0:
            faces[i] = face[[0, 2, 1]]
    used = np.unique(faces)
    return points[used], np.searchsorted(used, faces)


def split(path: Path) -> None:
    stage = Usd.Stage.Open(str(path))
    for side in ("left", "right"):
        root = f"/panda/panda_{side}finger/collisions"
        collisions = stage.GetPrimAtPath(root)
        if not collisions.IsInstance():
            print(f"{path.name} {side}: already split")
            continue
        collisions.SetInstanceable(False)
        finger = stage.GetPrimAtPath(f"{root}/panda_gsmini_finger_{side}")
        source = stage.GetPrimAtPath(f"{finger.GetPath()}/node_STL_BINARY_")
        mesh = UsdGeom.Mesh(source.GetChild("mesh"))
        cache = UsdGeom.XformCache()
        to_finger = cache.GetLocalToWorldTransform(mesh.GetPrim()) * cache.GetLocalToWorldTransform(finger).GetInverse()
        points = np.array([to_finger.Transform(Gf.Vec3d(*map(float, p))) for p in mesh.GetPointsAttr().Get()])
        assert set(mesh.GetFaceVertexCountsAttr().Get()) == {3}
        triangles = points[np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
        source.SetActive(False)

        for name, box in {**PIECES, "protector": PROTECTOR[side]}.items():
            vertices, faces = _piece_hull(triangles, box)
            piece = UsdGeom.Mesh.Define(stage, f"{finger.GetPath()}/{name}")
            piece.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in vertices])
            piece.CreateFaceVertexCountsAttr([3] * len(faces))
            piece.CreateFaceVertexIndicesAttr([int(i) for i in faces.flatten()])
            piece.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdPhysics.CollisionAPI.Apply(piece.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(piece.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        print(f"{path.name} {side}: split")
    stage.GetRootLayer().Save()


for usd in USDS:
    split(GRIPPER_DIR / usd)
