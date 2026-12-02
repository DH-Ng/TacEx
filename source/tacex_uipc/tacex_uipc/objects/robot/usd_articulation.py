"""Reads the kinematic tree of a USD robot and removes its physics, so that Isaac Sim only renders it."""

from __future__ import annotations

import dataclasses
import numpy as np

from pxr import Usd, UsdGeom, UsdPhysics

from ..constraints.geometric_attachment import _collision_prims, _to_world, _world_matrix


@dataclasses.dataclass
class Link:
    name: str
    path: str
    transform: np.ndarray  # world transform (4, 4, column vector convention, incl. scale) in the zero configuration
    mass: float
    collision_points: list[np.ndarray]  # world points of every collision mesh
    group: int = -1


@dataclasses.dataclass
class Joint:
    name: str
    prismatic: bool
    parent: int  # group index
    child: int
    anchor: np.ndarray  # world, zero configuration
    axis: np.ndarray  # world unit vector, zero configuration
    lower: float  # rad or m
    upper: float


@dataclasses.dataclass
class Articulation:
    links: list[Link]
    joints: list[Joint]  # ordered from the base to the tips
    num_groups: int  # links connected by fixed joints form one rigid group, group 0 is the fixed base


def parse_articulation(root: Usd.Prim) -> Articulation:
    """Reads links (rigid bodies) and joints below ``root``."""
    links, joint_prims = [], []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            transform = np.array(omni_world_matrix(prim)).T
            mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get() if prim.HasAPI(UsdPhysics.MassAPI) else None
            meshes = []
            for collider in _collision_prims(prim):
                for sub in Usd.PrimRange(collider, Usd.TraverseInstanceProxies()):
                    if sub.IsA(UsdGeom.Mesh):
                        local = np.asarray(UsdGeom.Mesh(sub).GetPointsAttr().Get(), dtype=np.float64)
                        meshes.append(_to_world(local, _world_matrix(sub)))
            links.append(Link(prim.GetName(), str(prim.GetPath()), transform, float(mass or 0.0), meshes))
        if prim.IsA(UsdPhysics.Joint):
            joint_prims.append(prim)
    index = {link.path: i for i, link in enumerate(links)}

    # union-find over the fixed joints
    parent_of = list(range(len(links)))

    def find(i: int) -> int:
        while parent_of[i] != i:
            i = parent_of[i]
        return i

    moving = []
    for prim in joint_prims:
        joint = UsdPhysics.Joint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not body0 or not body1:
            continue  # joint to the world: fixed base
        a, b = index[str(body0[0])], index[str(body1[0])]
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            moving.append((prim, a, b))
        else:
            parent_of[find(b)] = find(a)

    # groups in the order of the tree, starting at the base (the link which is no child of a moving joint)
    children = {find(b) for _, _, b in moving}
    base = [find(i) for i in range(len(links)) if find(i) not in children]
    if len(set(base)) != 1:
        raise ValueError(f"Expected one base in '{root.GetPath()}', found {len(set(base))}.")
    order = [base[0]]
    joints = []
    pending = list(moving)
    while pending:
        ready = [m for m in pending if find(m[1]) in order]
        if not ready:
            raise ValueError("The joints do not form a tree starting at the base.")
        for item in ready:
            prim, a, b = item
            pending.remove(item)
            order.append(find(b))
            prismatic = prim.IsA(UsdPhysics.PrismaticJoint)
            api = UsdPhysics.PrismaticJoint(prim) if prismatic else UsdPhysics.RevoluteJoint(prim)
            joint = UsdPhysics.Joint(prim)
            body = links[a].transform
            rotation = body[:3, :3] / np.linalg.norm(body[:3, :3], axis=0)
            local_pos = np.array(joint.GetLocalPos0Attr().Get(), dtype=np.float64)
            q = joint.GetLocalRot0Attr().Get()
            local_rot = _quat_to_matrix(np.array([q.GetReal(), *q.GetImaginary()], dtype=np.float64))
            axis = rotation @ local_rot @ np.eye(3)["XYZ".index(api.GetAxisAttr().Get())]
            lower, upper = api.GetLowerLimitAttr().Get(), api.GetUpperLimitAttr().Get()
            if not prismatic:
                lower, upper = np.deg2rad(lower), np.deg2rad(upper)
            joints.append(
                Joint(
                    prim.GetName(),
                    prismatic,
                    parent=order.index(find(a)),
                    child=len(order) - 1,
                    anchor=(body @ np.append(local_pos, 1.0))[:3],
                    axis=axis / np.linalg.norm(axis),
                    lower=float(lower),
                    upper=float(upper),
                )
            )
    for i, link in enumerate(links):
        link.group = order.index(find(i))
    return Articulation(links, joints, len(order))


def remove_physics(root: Usd.Prim):
    """Removes the physics of the robot, so that PhysX does not simulate it."""
    # colliders inside of instances can only be disabled after de-instancing (which can reveal nested instances).
    # Otherwise they stay active and break the PhysX shapes of Isaac robots which use the same USD.
    while instances := [prim for prim in Usd.PrimRange(root) if prim.IsInstance()]:
        for prim in instances:
            prim.SetInstanceable(False)
    for prim in list(Usd.PrimRange(root)):
        if prim.IsA(UsdPhysics.Joint):
            prim.SetActive(False)
            continue
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)


def omni_world_matrix(prim: Usd.Prim):
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
