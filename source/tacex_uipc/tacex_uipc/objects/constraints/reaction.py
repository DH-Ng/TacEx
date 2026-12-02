"""Helpers to compute the wrench which attached UIPC objects exert on Isaac bodies."""

from __future__ import annotations

import numpy as np
import weakref
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation

from uipc.core import ContactSystemFeature
from uipc.geometry import Geometry

if TYPE_CHECKING:
    from uipc.geometry import SimplicialComplex

    from isaaclab.assets import RigidObject

    from ...sim import UipcSim

# contact forces of the last frame per uipc sim, shared by all attachments
_contact_force_cache = weakref.WeakKeyDictionary()


def lumped_vertex_masses(tet_mesh: SimplicialComplex, density: float) -> np.ndarray:
    """Mass of every vertex of a tet mesh: a quarter of the mass of each adjacent tet. Shape is (V,)."""
    points = np.asarray(tet_mesh.positions().view(), dtype=np.float64).reshape(-1, 3)
    tets = np.asarray(tet_mesh.tetrahedra().topo().view()).reshape(-1, 4)
    v = points[tets]
    volumes = np.abs(np.linalg.det(v[:, 1:] - v[:, :1])) / 6.0
    masses = np.zeros(points.shape[0])
    np.add.at(masses, tets, (density * volumes / 4.0)[:, None])
    return masses


def contact_forces(uipc_sim: UipcSim) -> np.ndarray:
    """Contact (normal and friction) force on every vertex of the UIPC world in the last step [N].

    Returns:
        Forces in world frame, indexed by global vertex index (see :attr:`UipcObject.global_vertex_offset`). The array
        ends at the last vertex in contact. Shape is (V, 3).
    """
    frame = uipc_sim.world.frame()
    cached = _contact_force_cache.get(uipc_sim)
    if cached is not None and cached[0] == frame:
        return cached[1]

    feature = uipc_sim.world.features().find(ContactSystemFeature)
    indices, gradients = [np.zeros(0, dtype=np.int64)], [np.zeros((0, 3))]
    for kind in ("PT", "EE", "PE", "PP", "PH"):  # PH: half planes, i.e. the ground
        for part in ("+N", "+F"):
            geometry = Geometry()
            feature.contact_gradient(kind + part, geometry)
            index, gradient = geometry.instances().find("i"), geometry.instances().find("grad")
            if index is None or gradient is None:
                continue
            indices.append(np.array(index.view(), dtype=np.int64).reshape(-1))
            gradients.append(np.array(gradient.view(), dtype=np.float64).reshape(-1, 3))
    indices = np.concatenate(indices)
    forces = np.zeros((int(indices.max()) + 1 if indices.size else 0, 3))
    # the gradients belong to the incremental potential: force = -gradient / dt^2
    np.add.at(forces, indices, -np.concatenate(gradients) / uipc_sim.cfg.dt**2)
    _contact_force_cache[uipc_sim] = (frame, forces)
    return forces


def body_com_position_w(asset: Articulation | RigidObject, body_id: list[int] | None) -> np.ndarray:
    """Current world position of a body's center of mass, read from the physics simulation (first instance).

    Args:
        asset: The articulation or rigid object.
        body_id: The body of an articulation. Ignored for a rigid object, which has a single body.
    """
    if isinstance(asset, Articulation):
        pose = asset.root_physx_view.get_link_transforms()[0, body_id[0]].cpu()
        com_b = asset.root_physx_view.get_coms()[0, body_id[0], :3].cpu()
    else:
        pose = asset.root_physx_view.get_transforms()[0].cpu()
        com_b = asset.root_physx_view.get_coms().reshape(-1, 7)[0, :3].cpu()
    quat = math_utils.convert_quat(pose[3:7], to="wxyz")
    return (pose[:3] + math_utils.quat_apply(quat, com_b)).numpy().astype(np.float64)
