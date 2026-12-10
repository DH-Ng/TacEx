from __future__ import annotations

import datetime
import pathlib
import time
from collections.abc import Callable
from typing import Literal

import numpy as np

import omni.log
import omni.usd
import usdrt
import usdrt.Usd
from pxr import UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass


from uipc import Logger, Timer
from uipc.core import Engine, Scene, SceneIO, World
from uipc.geometry import extract_surface, ground
from uipc.unit import GPa

from tacex_uipc.objects import UipcObject
from tacex_uipc.utils import MeshGenerator, add_barycentric_primvar, create_surf_tri_vis_material


@configclass
class UipcSimCfg:
    device: str | None = "cuda"

    update_render_meshes: bool = True

    debug_vis: bool = False
    """Show the triangle outlines of the meshes created by :meth:`UipcSim.init_libuipc_scene_rendering` (libuipc
    sample scenes).

    The simulation meshes of uipc objects are visualized via the objects' ``debug_vis`` (triangle outlines, or the
    simulation mesh wireframe for objects with a separate render mesh).
    """

    dt: float | None = None
    """Time step [s]. ``None`` (default): the physics time step of the Isaac simulation, which the two-way coupling
    (:class:`UipcIsaacCoupling`) requires anyway. The resolved value is written back into this config."""

    sanity_check_enable: bool = True
    sanity_check_mode: str = "quiet"
    """
    Options: "quiet", "normal"
    "quiet" = do not export mesh
    """

    workspace: str | None = None
    """Directory for the libuipc workspace files (e.g. ``systems.json``, ``sanity_check/``, frames of
    :meth:`UipcSim.save_frame`).

    If ``None`` (default), a new directory ``logs/uipc/<YYYY-mm-dd_HH-MM-SS>`` in the current working directory is
    created for every :class:`UipcSim` (suffix ``_1``, ``_2``, ... if it exists already). Set it explicitly to replay
    frames saved in a previous run (:meth:`UipcSim.replay_frame`). The resolved path is :attr:`UipcSim.workspace`.
    """

    logger_level: str = "Error"

    gravity: tuple = (0.0, 0.0, -9.8)
    ground_height: float | None = 0.0
    """Height of the ground half-plane along :attr:`ground_normal`. ``None``: no ground.

    A vertex below the ground makes libuipc abort the process in the next step (``toi > 0`` assert). Hence, objects are
    checked when they are placed, see :attr:`ground_violation`.
    """
    ground_normal: tuple = (0.0, 0.0, 1.0)

    ground_violation: Literal["raise", "lift"] = "raise"
    """What happens if an object is placed with vertices below the ground (before the first step, and when it is
    teleported via its ``write_*_to_sim`` methods):

    - ``"raise"``: raise a :class:`UipcSimError` that names the object, its lowest point and the ground height.
    - ``"lift"``: shift the object along the ground normal onto the ground (at contact distance ``d_hat``) and warn.
    """

    check_divergence: bool = True
    """Raise a :class:`UipcSimError` if a step results in non-finite (NaN/inf) positions.

    Note: errors which trip an assert inside libuipc (e.g. a NaN index in the linear system) still abort the process.
    """

    slow_step_warning_s: float | None = 2.0
    """Warn (once per 100 steps at most) if a single step takes longer than this [s], which usually means that the
    Newton solver struggles, e.g. with intersecting or strongly compressed meshes. ``None`` disables it."""

    @configclass
    class Newton:
        max_iter: int = 1024

        min_iter: int = 1

        use_adaptive_tol: bool = False

        # convergence tolerances
        velocity_tol: float = 0.05
        """Convergence tolerance 1)
        max(dx*dt) <= velocity_tol
        """

        ccd_tol: float = 1.0
        """Convergence tolerance 2)
        ccd_toi >= ccd_tol
        """

        transrate_tol: float = 0.1 / 1.0
        """Convergence tolerance 3)
        max dF <=  dF <= transform_tol * dt

        e.g. 0.1/1.0 = 10%/s change in transform
        """

    newton: Newton = Newton()

    @configclass
    class LinearSystem:
        solver: str = "linear_pcg"
        """
        Options: linear_pcg,
        """

        tol_rate: float = 1e-3

    linear_system: LinearSystem = LinearSystem()

    @configclass
    class LineSearch:
        max_iter: int = 8

        report_energy: bool = False

    line_search: LineSearch = LineSearch()

    @configclass
    class Contact:
        enable: bool = True

        enable_friction: bool = True

        default_friction_ratio: float = 0.5

        default_contact_resistance: float = 10.0
        """
        in [GPa]
        """

        constitution: str = "ipc"

        d_hat: float = 0.001

        eps_velocity: float = 0.01
        """
        in [m/s]
        """

    contact: Contact = Contact()

    collision_detection_method: str = "linear_bvh"
    """
    Options: linear_bvh, informative_linear_bvh
    """

    diff_sim: bool = False


class UipcSimError(RuntimeError):
    """An invalid state of the UIPC simulation, e.g. vertices below the ground or a diverged step."""


class UipcSim:
    cfg: UipcSimCfg

    _instance: UipcSim | None = None
    """The single UipcSim of the process (libuipc itself has no singleton for Engine/World/Scene)."""

    @classmethod
    def instance(cls) -> UipcSim | None:
        """The :class:`UipcSim` of the process, or ``None`` if there is none (like ``SimulationContext.instance()``)."""
        return cls._instance

    @classmethod
    def clear_instance(cls) -> None:
        """Release the singleton, so that a new :class:`UipcSim` can be created (like ``SimulationContext.clear_instance()``)."""
        cls._instance = None

    def __init__(self, cfg: UipcSimCfg = UipcSimCfg()):
        """Initialize the uipc simulation.

        Raises:
            RuntimeError: If a UipcSim already exists. Only one is allowed per process.
        """
        if UipcSim._instance is not None:
            raise RuntimeError("UipcSim already exists. Call UipcSim.clear_instance() before creating a new one.")
        # will be initialized in `setup_sim()`
        self.isaac_sim = None
        self.cfg: UipcSimCfg = cfg

        Timer.enable_all()
        if self.cfg.logger_level == "Error":
            Logger.set_level(Logger.Error)
        elif self.cfg.logger_level == "Info":
            Logger.set_level(Logger.Info)

        self.workspace: str = self._resolve_workspace()
        """Directory of the libuipc workspace files (see :attr:`UipcSimCfg.workspace`)."""
        omni.log.info(f"UIPC workspace: {self.workspace}")

        if self.cfg.dt is None:
            isaac_sim = sim_utils.SimulationContext.instance()
            if isaac_sim is None:
                raise ValueError("UipcSimCfg.dt is None (= physics dt), but there is no SimulationContext. Set dt.")
            self.cfg.dt = isaac_sim.get_physics_dt()

        self.engine: Engine = Engine(backend_name=self.cfg.device, workspace=self.workspace)
        self.world: World = World(self.engine)

        # update uipc default config with our config
        uipc_config = Scene.default_config()
        uipc_config["dt"] = self.cfg.dt
        uipc_config["sanity_check"] = {"enable": self.cfg.sanity_check_enable, "mode": self.cfg.sanity_check_mode}
        uipc_config["gravity"] = [[self.cfg.gravity[0]], [self.cfg.gravity[1]], [self.cfg.gravity[2]]]
        uipc_config["collision_detection"]["method"] = self.cfg.collision_detection_method
        uipc_config["contact"] = {
            "enable": self.cfg.contact.enable,
            "constitution": self.cfg.contact.constitution,
            "d_hat": self.cfg.contact.d_hat,
            "eps_velocity": self.cfg.contact.eps_velocity,
            "friction": {"enable": self.cfg.contact.enable_friction},
        }
        uipc_config["diff_sim"] = {
            "enable": self.cfg.diff_sim,
        }
        uipc_config["line_search"] = {
            "max_iter": self.cfg.line_search.max_iter,
            "report_energy": self.cfg.line_search.report_energy,
        }
        uipc_config["linear_system"] = {
            "solver": self.cfg.linear_system.solver,
            "tol_rate": self.cfg.linear_system.tol_rate,
        }

        uipc_config["newton"] = {
            "ccd_tol": self.cfg.newton.ccd_tol,
            "max_iter": self.cfg.newton.max_iter,
            "min_iter": self.cfg.newton.min_iter,
            "use_adaptive_tol": self.cfg.newton.use_adaptive_tol,
            "velocity_tol": self.cfg.newton.velocity_tol,
            "transrate_tol": self.cfg.newton.transrate_tol,
        }

        self.scene = Scene(uipc_config)

        # create ground
        if self.cfg.ground_height is not None:
            ground_obj = self.scene.objects().create("ground")
            uipc_ground = ground(self.cfg.ground_height, self.cfg.ground_normal)
            ground_obj.geometries().create(uipc_ground)

        # set default friction ratio and contact resistance
        self.scene.contact_tabular().default_model(
            friction_rate=self.cfg.contact.default_friction_ratio,
            resistance=self.cfg.contact.default_contact_resistance * GPa,
            enable=self.cfg.contact.enable,
        )

        # for rendering: used to extract which points belong to which surface mesh
        self._surf_vertex_offsets = [0]

        self._fabric_meshes = []
        # owner (uipc object) of each fabric mesh in `_fabric_meshes`
        self._fabric_mesh_owners: list[UipcObject] = []
        # index in `_fabric_meshes` -> uipc object with a separate render mesh (see `RenderMeshCfg`)
        self._render_mesh_owners: dict[int, UipcObject] = {}
        self.uipc_objects: list[UipcObject] = []
        # run by `setup_sim` before the world is initialized (see `add_pre_setup_callback`)
        self._pre_setup_callbacks: list[Callable[[], None]] = []
        self._post_step_callbacks: list[Callable[[], None]] = []
        # surface points read by the divergence check of the last step, reused once by the render update
        self._step_surface_points = None
        self._validated = False
        self._last_slow_step_warning = -1000

        self.stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())

        # for updating render meshes
        self.sio = SceneIO(self.scene)

        # register last, so that a failed init does not leave a half-built instance
        UipcSim._instance = self

    def __del__(self):
        """Unsubscribe from the callbacks."""
        # clear debug visualization
        if getattr(self, "_debug_vis_handle", None):
            self._debug_vis_handle.unsubscribe()
            self._debug_vis_handle = None

    def _resolve_workspace(self) -> str:
        """Creates the workspace directory: the configured one, or a new ``logs/uipc/<timestamp>`` directory."""
        if self.cfg.workspace is not None:
            workspace = pathlib.Path(self.cfg.workspace).expanduser().resolve()
            workspace.mkdir(parents=True, exist_ok=True)
            return str(workspace)

        root = pathlib.Path.cwd() / "logs" / "uipc"
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        # unique per UipcSim: mkdir(exist_ok=False) is atomic, so parallel runs never share a directory
        for i in range(1000):
            workspace = root / (stamp if i == 0 else f"{stamp}_{i}")
            try:
                workspace.mkdir()
                return str(workspace)
            except FileExistsError:
                continue
        raise RuntimeError(f"Could not create a UIPC workspace directory in {root}.")

    def add_pre_setup_callback(self, callback: Callable[[], None]):
        """Calls ``callback`` in :meth:`setup_sim`, after all objects are created and before the world is initialized.

        E.g. for attachments which have to be created after all other UIPC objects.
        """
        self._pre_setup_callbacks.append(callback)

    def add_post_step_callback(self, callback: Callable[[], None]):
        """Calls ``callback`` after every :meth:`step`, once the new state is retrieved."""
        self._post_step_callbacks.append(callback)

    def setup_sim(self):
        while self._pre_setup_callbacks:
            self._pre_setup_callbacks.pop(0)()

        self.world.init(self.scene)
        self.world.retrieve()

        # embed separate render meshes into their simulation meshes (rest configuration as seen by uipc)
        if self._render_mesh_owners:
            all_surf_points = self.sio.simplicial_surface(2).positions().view().reshape(-1, 3)
            for i, owner in self._render_mesh_owners.items():
                owner.init_render_mesh_mapping(
                    all_surf_points[self._surf_vertex_offsets[i] : self._surf_vertex_offsets[i + 1]]
                )

        # initialize callbacks
        self.isaac_sim: sim_utils.SimulationContext = sim_utils.SimulationContext.instance()
        self.isaac_sim.add_physics_callback("uicp_step", self.step)

        if self.cfg.update_render_meshes:
            self.isaac_sim.add_physics_callback("uicp_update_render_meshes", self.update_render_meshes)

    def step(self, dt=0):
        if not self._validated:
            # before the first advance: the objects are initialized now, spawn poses can be checked
            for obj in self.uipc_objects:
                obj.ensure_above_ground()
            self._validated = True

        self._step_surface_points = None
        start = time.perf_counter()
        self.world.advance()
        self.world.retrieve()
        duration = time.perf_counter() - start

        frame = self.world.frame()
        if (
            self.cfg.slow_step_warning_s is not None
            and duration > self.cfg.slow_step_warning_s
            and frame - self._last_slow_step_warning >= 100
        ):
            self._last_slow_step_warning = frame
            omni.log.warn(
                f"UIPC step {frame} took {duration:.1f} s (> slow_step_warning_s = {self.cfg.slow_step_warning_s} s)."
                " The Newton solver probably struggles, e.g. with (nearly) intersecting or strongly compressed meshes."
            )
        if self.cfg.check_divergence:
            self._check_finite()

        for callback in self._post_step_callbacks:
            callback()

    """
    Validation.
    """

    def ground_lift(self, points_w: np.ndarray, name: str) -> np.ndarray | None:
        """Checks that the points (world frame, shape (N, 3)) are above the ground.

        Returns:
            ``None`` if they are (or if there is no ground). Otherwise, with :attr:`UipcSimCfg.ground_violation`
            ``"lift"``, the translation that lifts them onto the ground.

        Raises:
            UipcSimError: If points are below the ground and ``ground_violation`` is ``"raise"``.
        """
        if self.cfg.ground_height is None or len(points_w) == 0:
            return None
        normal = np.asarray(self.cfg.ground_normal, dtype=np.float64)
        normal /= np.linalg.norm(normal)
        heights = np.asarray(points_w, dtype=np.float64).reshape(-1, 3) @ normal
        lowest = float(heights.min())
        if lowest > self.cfg.ground_height:
            return None
        message = (
            f"UIPC object '{name}' has vertices below the ground: lowest point at {lowest:.5f} m, ground at"
            f" {self.cfg.ground_height:.5f} m (along the normal {tuple(normal.round(3))})."
        )
        if self.cfg.ground_violation == "raise":
            raise UipcSimError(
                message + " libuipc would abort in the next step. Place the object higher, lower"
                " `UipcSimCfg.ground_height` or set `UipcSimCfg.ground_violation='lift'`."
            )
        shift = (self.cfg.ground_height + self.cfg.contact.d_hat - lowest) * normal
        omni.log.warn(message + f" Lifted it by {np.linalg.norm(shift):.5f} m.")
        return shift

    def surface_points(self) -> np.ndarray:
        """Current surface points of all meshes, in world frame. Shape is (N, 3)."""
        return self.sio.simplicial_surface(2).positions().view().reshape(-1, 3)

    def _check_finite(self):
        points = self._step_surface_points = self.surface_points()
        if np.isfinite(points).all():
            return
        names = []
        for i in range(len(self._surf_vertex_offsets) - 1):
            part = points[self._surf_vertex_offsets[i] : self._surf_vertex_offsets[i + 1]]
            if not np.isfinite(part).all():
                owner = self._fabric_mesh_owners[i] if i < len(self._fabric_mesh_owners) else None
                names.append(owner.cfg.prim_path if owner is not None else f"mesh {i}")
        raise UipcSimError(
            f"UIPC diverged in step {self.world.frame()}: non-finite positions of {names or 'some meshes'}. Usual"
            " causes: intersecting meshes, too large time steps or forces, or too stiff attachments."
        )

    def reset(self):
        # self.world.recover(0) # go back to frame 0
        # geom = self.scene.geometries()
        # geo_slot, _ = geom.find(1)
        # test = view(geo_slot.geometry().positions())
        # test = self.init_pos
        # self.world.advance()

        # new_test = view(geo_slot.geometry().positions())

        # short_cut_trans = geo_slot.geometry().transforms().view()
        self.world.retrieve()
        self._step_surface_points = None
        self.update_render_meshes()

    def update_render_meshes(self, dt=0):
        # reuse the points read by the divergence check of this step (no teleport can happen in between)
        all_trimesh_points = self._step_surface_points
        self._step_surface_points = None
        if all_trimesh_points is None:
            all_trimesh_points = self.surface_points()
        # triangles = self.sio.simplicial_surface(2).triangles().topo().view()
        for i, fabric_prim in enumerate(self._fabric_meshes):
            trimesh_points = all_trimesh_points[self._surf_vertex_offsets[i] : self._surf_vertex_offsets[i + 1]]
            owner = self._render_mesh_owners.get(i)
            if owner is not None:
                # separate render mesh: reconstruct render vertices from the embedding in the simulation mesh
                owner.update_sim_mesh_vis(trimesh_points)
                trimesh_points = owner.compute_render_points(trimesh_points)

            fabric_mesh_points = fabric_prim.GetAttribute("points")
            fabric_mesh_points.Set(usdrt.Vt.Vec3fArray(trimesh_points))

            # deformation visualization (e.g. elastic energy/forces), see `UipcDeformableObjectCfg.debug_deformation_vis`
            vis_owner = self._fabric_mesh_owners[i] if i < len(self._fabric_mesh_owners) else None
            if vis_owner is not None and getattr(vis_owner.cfg, "debug_deformation_vis", False):
                surf_points = all_trimesh_points[self._surf_vertex_offsets[i] : self._surf_vertex_offsets[i + 1]]
                vis_owner.update_deformation_vis(surf_points, trimesh_points)

            # if self.cfg.debug_vis:
            #     # draw surface mesh
            #     triangles = self.sio.simplicial_surface(2).triangles()
            #     for i in range(0, len(trimesh_points), 3):
            #         test = trimesh_points
            #         # draw.draw_points(tet_points, [(255, 255, 255, 1)] * len(tet_points), [40] * len(tet_points))
            #         # draw.draw_lines(
            #         #     [tet_points[0]] * 2, tet_points[1:], color * 2, [10] * 2
            #         # )  # draw from point 0 to every other point (3 times 0, cause line from 0 to the other 3 points)
            #         # draw.draw_lines([tet_points[1]] * 1, tet_points[2:], color * 1, [10] * 1)

        # if self.isaac_sim is not None:
        #     # additional render call to somewhat mitigate render delay
        #     self.isaac_sim.render()

    @staticmethod
    def get_sim_time_report(as_json: bool = False):
        report = None
        if as_json:
            report = Timer.report_as_json()
        else:
            Timer.report()
        return report

    def save_frame(self):
        """Saves the current frame into multiple files, which can be retrieved to replay the animation later.

        For replaying use the method `replay_frames`
        """
        self.world.dump()

    # for replaying already computed uipc simulation results
    def replay_frame(self, frame_num):
        """

        Won't work if the loaded tet meshes are different!
        """
        # frame_num = self.world.frame() + 1
        if self.world.recover(frame_num):
            self.world.retrieve()
        else:
            print(f"No data for frame {frame_num}.")

    def init_libuipc_scene_rendering(self):
        """Render method for "standalone" libuipc scenes (e.g. the examples in tacex_uipc/examples/libuipc-samples).

        The method simply creates UsdGeom meshes and updates each mesh in Isaac Sim with the data from libuipc simulation.
        The main difference to the "IsaacLab x UIPC" render method is, that we define each mesh (and not load it from a usd file) and
        that we update **every mesh**.

        With our IsaacLab x UIPC workflow, we have meshes that are not updated by uipc (e.g. robots) and we load the meshes from USD files.
        """
        num_objs = self.scene.objects().size()
        for obj_id in range(1, num_objs):
            # print("obj id ", obj_id)
            obj = self.scene.objects().find(obj_id)
            obj_geometry_ids = obj.geometries().ids()
            obj_name = obj.name()

            # create prim for each geometry
            for id in obj_geometry_ids:
                scene_geom = self.scene.geometries()
                geo_slot, geo_slot_rest = scene_geom.find(id)
                # extract_surface
                geom = geo_slot.geometry()

                # create a mesh for each instance (we keep it simple here and dont clone the prim like in IsaacLab workflow)
                num_geom = geom.instances().size()
                for instance_num in range(num_geom):
                    id += instance_num
                    # spawn a usd mesh in Isaac
                    stage = omni.usd.get_context().get_stage()
                    prim_path = f"/World/{obj_name}_{id}"
                    prim = UsdGeom.Mesh.Define(stage, prim_path)

                    dim = geom.dim()
                    if dim == 2:
                        # e.g. cloth
                        surf = geom
                    else:
                        # extract_surface only possible for tetrahedra meshes
                        surf = extract_surface(geom)

                    surf_tri = surf.triangles().topo().view().reshape(-1).tolist()
                    surf_points_world = surf.positions().view().reshape(-1, 3)

                    MeshGenerator.update_usd_mesh(gprim=prim, surf_points=surf_points_world, triangles=surf_tri)

                    # setup mesh updates via Fabric
                    fabric_stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
                    fabric_prim = fabric_stage.GetPrimAtPath(usdrt.Sdf.Path(prim_path))

                    # Tell OmniHydra to render points from Fabric
                    if not fabric_prim.HasAttribute("Deformable"):
                        fabric_prim.CreateAttribute("Deformable", usdrt.Sdf.ValueTypeNames.PrimTypeTag, True)

                    stage_id = omni.usd.get_context().get_stage_id()
                    fabric_id = fabric_stage.GetFabricId()

                    hier = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(fabric_id, stage_id)
                    hier.set_world_xform(usdrt.Sdf.Path(prim_path), usdrt.Gf.Matrix4d(1))
                    hier.update_world_xforms()

                    if self.cfg.debug_vis:
                        add_barycentric_primvar(prim)
                        mat_path = "/World/Materials/TriangleOutlineMat"
                        stage = omni.usd.get_context().get_stage()
                        mat = stage.GetPrimAtPath(mat_path)
                        if not mat.IsValid():
                            mat = create_surf_tri_vis_material(
                                mat_path=mat_path,
                                primvar_name="baryCoord",
                                outline_color=(0.8, 0.8, 0.8),
                                outline_width=0.05,
                                base_color=(0.0, 0.0, 0.8),
                            )

                        # bind material with fabric
                        rel = fabric_prim.GetRelationship(usdrt.UsdShade.Tokens.materialBinding)
                        rel.SetTargets([mat_path])

                    # add fabric meshes to uipc sim class for updating the render meshes
                    self._fabric_meshes.append(fabric_prim)

                    # save indices to later find corresponding points of the meshes for rendering
                    num_surf_points = surf_points_world.shape[0]
                    self._surf_vertex_offsets.append(self._surf_vertex_offsets[-1] + num_surf_points)
