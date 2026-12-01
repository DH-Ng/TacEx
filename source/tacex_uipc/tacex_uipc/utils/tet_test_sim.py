"""Small standalone libuipc simulations to check how a tet mesh behaves.

The simulation uses libuipc directly (no :class:`~tacex_uipc.UipcSim`, no Isaac Lab objects), so it is independent of
the Isaac Sim timeline and can run next to it. This module can be used/tested without Isaac Sim.

All quantities are in SI units (except the Young's modulus in MPa), z is up.
"""

from __future__ import annotations

import numpy as np
import tempfile
import trimesh
from dataclasses import dataclass

from uipc import Logger, builtin, view
from uipc.constitution import AffineBodyConstitution, ElasticModuli, SoftTransformConstraint, StableNeoHookean
from uipc.core import Engine, Scene, World
from uipc.geometry import flip_inward_triangles, ground, label_surface, label_triangle_orient, tetmesh
from uipc.unit import GPa, MPa

from .voxel_tet_mesh import (
    _CORNER_OFFSETS,
    _KUHN_TETS,
    _query_surface,
    boundary_faces,
    tet_volumes,
    voxel_tet_mesh,
)

SCENARIOS = ("drop", "indenter", "gelpad")
INDENTERS = ("sphere", "plate")

_MIN_GAP = 2e-4
"""Minimal initial distance between the bodies."""

_DRIVE_STIFFNESS = 1000.0
"""Stiffness of the constraint which moves the rigid body, relative to the stiffness of the deformable body."""


@dataclass
class TetTestSimCfg:
    """Settings of :class:`TetTestSim`."""

    scenario: str = "drop"
    """``"drop"``: the mesh falls onto the ground. ``"indenter"``: a rigid indenter presses onto the mesh, which is
    fixed at its bottom. ``"gelpad"``: the mesh is pressed as a rigid body onto a gelpad (the other mesh), which is
    fixed at its bottom."""

    youngs_modulus: float = 0.1
    """Young's modulus of the deformable body in MPa."""
    poisson_rate: float = 0.45
    mass_density: float = 1e3
    """In kg/m^3."""

    dt: float = 0.01
    d_hat: float = 1e-4
    """Contact distance of IPC in m."""
    friction: float = 0.5
    contact_resistance: float = 10.0
    """In GPa."""
    device: str = "cuda"

    drop_height: float = 0.005
    """Drop: initial distance between the mesh and the ground in m."""
    indenter: str = "sphere"
    """Indenter: ``"sphere"`` or ``"plate"``."""
    indenter_size: float = 0.005
    """Indenter: diameter of the sphere / edge length of the square plate in m."""
    depth: float = 0.001
    """Indentation depth in m. Indenter: measured from the top of the deformable body. Gelpad: measured from the
    first contact between object and gelpad."""
    press_time: float = 1.0
    """Indenter and gelpad: duration of the pressing motion in s. Afterwards the position is held."""
    flip_object: bool = True
    """Gelpad: rotate the object by 180 deg about x, so that a feature pointing up faces the gelpad."""


def _positive_tets(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    tets = np.array(tets, dtype=np.int64).reshape(-1, 4)
    negative = tet_volumes(points, tets) < 0
    tets[negative] = tets[negative][:, [0, 1, 3, 2]]
    return tets


def _indenter_mesh(shape: str, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Tet mesh of the indenter, centered in x and y, with its lowest point at z = 0."""
    if shape == "plate":
        points = _CORNER_OFFSETS * np.array([size, size, 0.2 * size])
        tets = _KUHN_TETS
    elif shape == "sphere":
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5 * size)
        points, tets, _, _ = voxel_tet_mesh(
            sphere.vertices, sphere.faces, resolution=8, conservative=False, snap_to_surface=True
        )
    else:
        raise ValueError(f"Unknown indenter '{shape}', use one of {INDENTERS}.")
    points = np.array(points, dtype=np.float64)
    lo, hi = points.min(axis=0), points.max(axis=0)
    points -= [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]]
    return points, _positive_tets(points, tets)


def _surface_samples(points: np.ndarray, triangles: np.ndarray, spacing: float) -> np.ndarray:
    """Vertices, triangle centers and points along the edges (at most ``spacing`` apart) of a triangle mesh."""
    edges = np.unique(np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
    start, end = points[edges[:, 0]], points[edges[:, 1]]
    count = np.clip(np.ceil(np.linalg.norm(end - start, axis=1) / spacing).astype(np.int64), 1, 200)
    t = (np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)) / np.repeat(count, count)
    along = np.repeat(start, count, axis=0) + t[:, None] * np.repeat(end - start, count, axis=0)
    return np.vstack([points[np.unique(triangles)], points[triangles].mean(axis=1), along])


def _distance_to_contact(body: tuple, gel: tuple, gap: float) -> float:
    """How far ``body``, located above ``gel``, can be moved down until the surfaces are ``gap`` apart.

    Args:
        body: Points and boundary triangles of the moved mesh.
        gel: Points and boundary triangles of the static mesh.
        gap: Final distance between the surfaces.
    """
    body_samples = _surface_samples(*body, spacing=gap)
    gel_samples = _surface_samples(*gel, spacing=gap)
    # relative to the gel, for the precision of the (single precision) distance queries
    origin = gel[0].mean(axis=0)
    body_points, gel_points = body[0] - origin, gel[0] - origin
    body_samples, gel_samples = body_samples - origin, gel_samples - origin
    moved = 0.0
    max_move = body_points[:, 2].max() - gel_points[:, 2].min()
    # conservative advancement: moving by d reduces no distance by more than d
    for _ in range(1000):
        shift = np.array([0.0, 0.0, moved])
        distance = min(
            _query_surface(body_samples - shift, gel_points, gel[1], "cpu")[1].min(),
            _query_surface(gel_samples + shift, body_points, body[1], "cpu")[1].min(),
        )
        if distance <= 1.2 * gap:
            return moved
        moved += distance - gap
        if moved > max_move:
            break
    raise ValueError("The object does not touch the gelpad when it is moved down onto it.")


class TetTestSim:
    """Test simulation of one deformable tet mesh. Call :meth:`step` to advance it."""

    def __init__(
        self,
        cfg: TetTestSimCfg,
        points: np.ndarray,
        tets: np.ndarray,
        other: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        """
        Args:
            cfg: Settings.
            points: Vertices of the tested tet mesh in world frame, shape (N, 3).
            tets: Tet vertex indices, shape (T, 4).
            other: Gelpad scenario only: points (world frame) and tets of the gelpad.

        Raises:
            ValueError: Invalid settings or meshes.
            RuntimeError: libuipc could not initialize the scene.
        """
        if cfg.scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario '{cfg.scenario}', use one of {SCENARIOS}.")
        if cfg.scenario == "gelpad" and other is None:
            raise ValueError("The gelpad scenario needs the tet mesh of the gelpad.")
        if not 0.0 <= cfg.poisson_rate < 0.5:
            raise ValueError(f"poisson_rate has to be in [0, 0.5), got {cfg.poisson_rate:g}.")
        for name in ("youngs_modulus", "mass_density", "dt", "d_hat", "contact_resistance", "indenter_size"):
            if getattr(cfg, name) <= 0.0:
                raise ValueError(f"{name} has to be positive, got {getattr(cfg, name):g}.")
        self.cfg = cfg
        self.frame = 0
        points = np.array(points, dtype=np.float64).reshape(-1, 3)
        tets = _positive_tets(points, tets)
        gap = max(2.0 * cfg.d_hat, _MIN_GAP)

        # -- initial configuration: (deformable body, rigid body or None)
        self._travel = 0.0
        rigid = None
        if cfg.scenario == "drop":
            points[:, 2] += max(cfg.drop_height, gap) - points[:, 2].min()
            body = (points, tets)
        elif cfg.scenario == "indenter":
            body = (points, tets)
            tool_points, tool_tets = _indenter_mesh(cfg.indenter, cfg.indenter_size)
            center = 0.5 * (points.min(axis=0) + points.max(axis=0))
            tool_points += [center[0], center[1], points[:, 2].max() + gap]
            rigid = (tool_points, tool_tets)
        else:
            gel_points = np.array(other[0], dtype=np.float64).reshape(-1, 3)
            body = (gel_points, _positive_tets(gel_points, other[1]))
            center = 0.5 * (points.min(axis=0) + points.max(axis=0))
            if cfg.flip_object:
                points = (points - center) * [1.0, -1.0, -1.0] + center
            gel_center = 0.5 * (gel_points.min(axis=0) + gel_points.max(axis=0))
            points[:, :2] += gel_center[:2] - center[:2]
            # start above the gelpad and move down to the first contact, which works for any gelpad shape
            points[:, 2] += gel_points[:, 2].max() + gap - points[:, 2].min()
            points[:, 2] -= _distance_to_contact(
                (points, boundary_faces(tets)), (gel_points, boundary_faces(body[1])), gap
            )
            rigid = (points, tets)
        if rigid is not None:
            self._travel = gap + cfg.depth

        self.rest_points: np.ndarray = body[0].copy()
        """Initial positions of the deformable body."""
        self.tets: np.ndarray = body[1]
        z = self.rest_points[:, 2]
        fixed = np.zeros(0, dtype=np.int64)
        if cfg.scenario != "drop":
            fixed = np.flatnonzero(z <= z.min() + 0.02 * np.ptp(z))
        self.fixed_vertices: np.ndarray = fixed

        # -- libuipc scene
        Logger.set_level(Logger.Error)
        self._workspace = tempfile.TemporaryDirectory(prefix="tet_test_sim_")
        self._engine = Engine(backend_name=cfg.device, workspace=self._workspace.name)
        self._world = World(self._engine)
        config = Scene.default_config()
        config["dt"] = cfg.dt
        config["gravity"] = [[0.0], [0.0], [-9.8]]
        config["sanity_check"] = {"enable": True, "mode": "quiet"}
        config["contact"]["d_hat"] = cfg.d_hat
        config["contact"]["friction"]["enable"] = True
        config["newton"]["velocity_tol"] = 0.05
        config["newton"]["transrate_tol"] = 0.1
        self._scene = Scene(config)
        self._scene.contact_tabular().default_model(cfg.friction, cfg.contact_resistance * GPa)

        mesh = self._uipc_mesh(self.rest_points, self.tets)
        moduli = ElasticModuli.youngs_poisson(cfg.youngs_modulus * MPa, cfg.poisson_rate)
        StableNeoHookean().apply_to(mesh, moduli, mass_density=cfg.mass_density)
        if len(fixed) > 0:
            view(mesh.vertices().find(builtin.is_fixed))[fixed] = 1
        self._body_slot = self._add_object("body", mesh)[1]

        self._rigid_slot = None
        self._rigid_rest = self._rigid_faces = None
        if rigid is not None:
            self._rigid_rest = rigid[0].copy()
            self._rigid_faces = boundary_faces(rigid[1])
            mesh = self._uipc_mesh(*rigid)
            AffineBodyConstitution().apply_to(mesh, 100.0 * MPa, mass_density=cfg.mass_density)
            # the strength ratio of the constraint is relative to the mass -> choose it such that the (light) rigid
            # body follows its target also against a stiff deformable body
            rest, rigid_tets = rigid
            mass = cfg.mass_density * float(tet_volumes(rest, rigid_tets).sum())
            stiffness = _DRIVE_STIFFNESS * cfg.youngs_modulus * 1e6 * float(np.ptp(rest, axis=0).max())
            strength = max(stiffness * cfg.dt**2 / mass, 100.0)
            SoftTransformConstraint().apply_to(mesh, np.array([strength, strength]))
            view(mesh.instances().find(builtin.is_dynamic))[:] = 0  # kinematic: only follows the constraint
            obj, self._rigid_slot = self._add_object("rigid", mesh)
            self._scene.animator().insert(obj, self._animate)

        self._ground_height = None
        if cfg.scenario == "drop":
            self._ground_height = 0.0
            self._scene.objects().create("ground").geometries().create(ground(0.0, (0.0, 0.0, 1.0)))

        self._world.init(self._scene)
        if not self._world.is_valid():
            self.close()
            raise RuntimeError(
                "libuipc could not initialize the scene (e.g. self-intersecting or inverted mesh, see the console)."
            )
        self._world.retrieve()

    def _uipc_mesh(self, points: np.ndarray, tets: np.ndarray):
        mesh = tetmesh(points.copy(), tets.copy())
        label_surface(mesh)
        label_triangle_orient(mesh)
        mesh = flip_inward_triangles(mesh)
        self._scene.contact_tabular().default_element().apply_to(mesh)
        return mesh

    def _add_object(self, name: str, mesh):
        obj = self._scene.objects().create(name)
        slot, _ = obj.geometries().create(mesh)
        return obj, slot

    def _animate(self, info):
        """Moves the rigid body down (called by libuipc during :meth:`step`)."""
        geo = info.geo_slots()[0].geometry()
        view(geo.instances().find(builtin.is_constrained))[0] = 1
        progress = min(1.0, (self.frame + 1) * self.cfg.dt / max(self.cfg.press_time, self.cfg.dt))
        target = np.eye(4)
        target[2, 3] = -self._travel * progress
        view(geo.instances().find(builtin.aim_transform))[0] = target

    def step(self):
        """Advances the simulation by one time step."""
        if self._world is None:
            raise RuntimeError("The simulation is closed.")
        self._world.advance()
        if not self._world.is_valid():
            raise RuntimeError(f"libuipc failed in frame {self.frame + 1}, see the console.")
        self._world.retrieve()
        self.frame += 1

    @property
    def time(self) -> float:
        return self.frame * self.cfg.dt

    @property
    def points(self) -> np.ndarray:
        """Current positions of the deformable body, same order as :attr:`rest_points`."""
        return np.array(self._body_slot.geometry().positions().view(), dtype=np.float64).reshape(-1, 3)

    @property
    def other_surface(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Points and triangles of the second body: the rigid body, or a quad for the ground."""
        if self._rigid_slot is not None:
            tf = np.array(self._rigid_slot.geometry().transforms().view()[0], dtype=np.float64)
            return self._rigid_rest @ tf[:3, :3].T + tf[:3, 3], self._rigid_faces
        if self._ground_height is not None:
            lo, hi = self.rest_points.min(axis=0), self.rest_points.max(axis=0)
            center, half = 0.5 * (lo + hi), float((hi - lo)[:2].max())
            corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * half
            corners += [center[0], center[1], self._ground_height]
            return corners, np.array([[0, 1, 2], [0, 2, 3]])
        return None

    def close(self):
        """Releases the libuipc objects."""
        if self._workspace is None:
            return
        self._body_slot = self._rigid_slot = None
        self._scene = self._world = self._engine = None
        self._workspace.cleanup()
        self._workspace = None
