# import pymesh
# from meshpy.tet import MeshInfo, build, Options
from omni.physx.scripts import deformableUtils
from pxr import Sdf, Usd, UsdGeom, Vt, Gf
import omni.usd


import numpy as np
import random

import wildmeshing as wm

from isaaclab.utils import configclass

from .native_output import isolate_native_output
from .tri_mesh_cleanup import TriMeshCleanupCfg, clean_tri_mesh
from .voxel_tet_mesh import voxel_tet_mesh
from .create_surf_triangle_vis_material import (
    add_barycentric_primvar,
    create_surf_tri_vis_material,
    assign_material_to_mesh_with_usd,
)


@configclass
class TetMeshCfg:
    """

    References:

    """

    stop_quality: int = 8
    """
    Max AMIPS energy for stopping mesh optimization.

    Larger means less optimization and sooner stopping.
    """

    max_its: int = 100
    """
    Max number of mesh optimization iterations.
    """

    epsilon_r: float = 0.01
    """ Relative envelope epsilon_r (definies the envelope size).

    -> Absolute epsilon = epsilon_r * diagonal_of_bbox.

    Smaller envelope preserves features better.
    Large Envelope + large edge_length = tetmesh with low res
    """

    edge_length_r: float = 0.05
    """ Relative target edge length l_r.

    -> Absolute l = l_r * diagonal_of_bbox.

    Smaller edge length gives denser mesh.
    """

    skip_simplify: bool = True
    """Simplify the input mesh"""

    coarsen: bool = True
    """ Coarsen the output mesh as much as possible"""

    log_level: int = 6
    """
    Log level, ranges from 0 to 6  (0 = most verbose, 6 = off).

    Note: wildmeshing prints to the console and writes ``__tracked_surface.stl`` regardless of the log level. Both are
    isolated by :class:`MeshGenerator` (temporary working directory, console output redirected to a log).
    """

    log_dir: str | None = None
    """Directory to keep the wildmeshing console output (``wildmeshing_<timestamp>.log``). ``None`` discards it."""

    cleanup: TriMeshCleanupCfg | None = TriMeshCleanupCfg()
    """Cleanup of the input triangle mesh (vertex welding etc.) before tetrahedralization. ``None`` disables it."""


@configclass
class VoxelTetMeshCfg:
    """Voxel-based tet mesh (alternative to the fTetWild based :class:`TetMeshCfg`).

    The surface mesh is voxelized on a regular grid and every voxel is split into 6 tetrahedra
    (see :func:`tacex_uipc.utils.voxel_tet_mesh.voxel_tet_mesh`). Robust for any input mesh and gives uniform,
    well conditioned tets, but the contact surface is a staircase (unless ``snap_to_surface``).

    Intended as coarse simulation "cage" for a detailed render mesh: uipc objects with this config render their
    original USD mesh with the tetrahedral render mapping by default (see :class:`tacex_uipc.objects.RenderMeshCfg`).
    """

    voxel_size: float | None = None
    """Edge length of a voxel in the local frame of the USD mesh. If ``None``, it is derived from ``resolution``."""

    resolution: int = 10
    """Number of voxels along the longest axis of the mesh bounding box. Used if ``voxel_size`` is ``None``."""

    conservative: bool = True
    """Keep all voxels touching the surface, i.e. the tet mesh encloses the whole USD mesh.

    Otherwise only voxels whose center is inside the mesh are kept.
    """

    snap_to_surface: bool = False
    """Move the boundary vertices onto the USD mesh surface (reduces the staircase of the contact surface).

    The tet mesh then no longer encloses the USD mesh completely.
    """

    min_volume_ratio: float = 0.1
    """Min. tet volume after snapping, relative to an unsnapped tet. Prevents (nearly) inverted tets."""

    snap_rounds: int = 5
    """Number of snapping rounds."""

    cleanup: TriMeshCleanupCfg | None = TriMeshCleanupCfg()
    """Cleanup of the input triangle mesh (vertex welding etc.) before tetrahedralization. ``None`` disables it."""


@configclass
class TriMeshCfg:
    """

    References:

    """

    stop_quality: int = 10
    """
    Max AMIPS energy for stopping mesh optimization.

    Larger means less optimization and sooner stopping.
    """

    max_its: int = 80
    """
    Max number of mesh optimization iterations.
    """

    epsilon_r: float = 1e-2
    """ Relative envelope epsilon_r (definies the envelope size).
    -> Absolute epsilon = epsilon_r * diagonal_of_bbox.

    Smaller envelope preserves features better.
    Larger Envelope + larger edge_length = tetmesh with low res
    """

    edge_length_r: float = 0.5
    """ Relative target edge length l_r.
    -> Absolute l = l_r * diagonal_of_bbox.

    Smaller edge length gives denser mesh.
    """

    skip_simplify: bool = False

    coarsen: bool = True

    log_level: int = 6
    """
    Log level, ranges from 0 to 6  (0 = most verbose, 6 = off).
    """


class MeshGenerator:
    def __init__(self, config: dict | TetMeshCfg | VoxelTetMeshCfg = None) -> None:
        self.voxel_cfg: VoxelTetMeshCfg | None = None
        # cleanup of the input mesh, ``TetMeshCfg.cleanup`` defaults apply if no config is given
        if config is None:
            cleanup = TriMeshCleanupCfg()
        elif isinstance(config, dict):
            cleanup = config.get("cleanup", TriMeshCleanupCfg())
        else:
            cleanup = getattr(config, "cleanup", None)
        if isinstance(cleanup, dict):
            cleanup = TriMeshCleanupCfg(**cleanup)
        self.cleanup_cfg: TriMeshCleanupCfg | None = cleanup

        if isinstance(config, VoxelTetMeshCfg):
            # voxel based meshing, no fTetWild tetrahedralizer needed
            self.voxel_cfg = config
            self.cfg = config.to_dict()
            self.tetrahedralizer = None
            return
        if config is None:
            config = TetMeshCfg().to_dict()
            print("No config for tet computation provided, using default settings.")
        elif type(config) is TetMeshCfg:
            config = config.to_dict()
        self.cfg = config

        # tetgen = pymesh.tetgen()
        # tetgen.points = mesh.vertices # Input points.
        # tetgen.triangles = mesh.faces # Input triangles

        # # set tetgen settings
        # for k, v in config.items():
        #     try:
        #         getattr(tetgen, k)
        #     except AttributeError:
        #         raise ValueError("invalid option for tet generation: %s" % k)
        #     else:
        #         if v is not None:
        #             setattr(tetgen, k, v)

        # tetgen.run() # Execute tetgen
        # mesh = tetgen.mesh # Extract output tetrahedral mesh.
        # print("tet mesh information ")
        # print(mesh.num_vertices, mesh.num_faces, mesh.num_voxels)
        # tet_points = mesh.vertices
        # tet_indices = mesh.voxels

        # use Wildmeshing
        # reference: https://github.com/wildmeshing/wildmeshing-python/blob/master/wildmeshing/runners.py
        with isolate_native_output("wildmeshing", log_dir=self.cfg.get("log_dir")):
            self._create_tetrahedralizer()

    def _create_tetrahedralizer(self):
        """Creates the fTetWild tetrahedralizer (prints to the console -> call inside `isolate_native_output`)."""
        self.tetrahedralizer = wm.Tetrahedralizer(
            stop_quality=self.cfg["stop_quality"],  # Specify max AMIPS energy for stopping mesh optimization"
            max_its=self.cfg["max_its"],  # Max number of mesh optimization iterations
            epsilon=self.cfg[
                "epsilon_r"
            ],  # relative envelope epsilon_r. Absolute epsilon = epsilon_r * diagonal_of_bbox
            edge_length_r=self.cfg[
                "edge_length_r"
            ],  # Relative target edge length l_r. Absolute l = l_r * diagonal_of_bbox
            skip_simplify=self.cfg["skip_simplify"],
            coarsen=self.cfg["coarsen"],
        )
        # Log level (0 = most verbose, 6 = off). Does not silence all output / debug files, see TetMeshCfg.log_level
        self.tetrahedralizer.set_log_level(self.cfg["log_level"])

    # def fix_mesh(self, mesh, detail="normal"):
    #     """
    #     Remesh the input mesh to remove degeneracies and improve triangle quality.

    #     Source: https://github.com/PyMesh/PyMesh/blob/main/scripts/fix_mesh.py
    #     Args:
    #         mesh (_type_): _description_
    #     """
    #     bbox_min, bbox_max = mesh.bbox
    #     diag_len = norm(bbox_max - bbox_min)
    #     print(f"diag_len = {diag_len}")
    #     if detail == "high":
    #         target_len = diag_len * 2.5e-3
    #     elif detail == "normal":
    #          target_len = diag_len * 5e-3 # adjusted values, cause we deal with very small objects, orig: 5e-3
    #     elif detail == "low":
    #         target_len = diag_len * 1e-2
    #     elif detail == "very low":
    #         target_len = diag_len * 5e-2

    #     print("Target resolution: {} mm".format(target_len))

    #     count = 0
    #     mesh, __ = pymesh.remove_duplicated_vertices(mesh, tol=target_len*1e-2)
    #     mesh, __ = pymesh.remove_degenerated_triangles(mesh, 100)
    #     #mesh, __ = pymesh.split_long_edges(mesh, target_len*2)
    #     num_vertices = mesh.num_vertices
    #     while True:
    #         mesh, __ = pymesh.collapse_short_edges(mesh, 1e-6, preserve_feature=True)
    #         mesh, __ = pymesh.collapse_short_edges(mesh, target_len,
    #                                                preserve_feature=True)
    #         mesh, __ = pymesh.remove_obtuse_triangles(mesh, 150.0, 100)
    #         if mesh.num_vertices == num_vertices:
    #             break

    #         num_vertices = mesh.num_vertices
    #         print(f"#v: {num_vertices}")
    #         count += 1
    #         if count > 10: break

    #     mesh = pymesh.resolve_self_intersection(mesh)
    #     mesh, __ = pymesh.remove_duplicated_faces(mesh)
    #     mesh = pymesh.compute_outer_hull(mesh)
    #     mesh, __ = pymesh.remove_duplicated_faces(mesh)
    #     mesh, __ = pymesh.remove_obtuse_triangles(mesh, 179.0, 5)
    #     mesh, __ = pymesh.remove_isolated_vertices(mesh)

    #     return mesh
    def generate_tet_mesh_for_prim(self, prim: UsdGeom.Mesh):
        """Generates a Tetrahedra mesh for the given gmesh.

        With wildmeshing its not guaranteed that the output tet mesh matches the input triangle mesh perfectly.

        Args:
            prim: The gmesh which should be converted into a tet mesh.

        Returns:
            tet_mesh_points: The points (x,y,z) of the tet mesh.
            tet_indices: The indices that define the meshes. 4 consecutive values make up a tetrahedra.
            surf_points: The points (x,y,z) which are at the surface of the tet mesh. The values also appear in tet_mesh_points,
                         but are returned separately for the surf_indices list.
            surf_indices: The indices that define the surface triangles of the tet mesh. 3 consecutive values make up a triangle.
                          The indices are defined w.r.t to the surf_points (and not the tet_mesh_points!).
        """
        # compute mesh
        points = np.array(prim.GetPointsAttr().Get())
        # triangles is a list of indices: every 3 consecutive indices form a triangle
        triangles = deformableUtils.triangulate_mesh(prim)

        tet_mesh_points, tet_indices, surf_points, surf_indices = self.compute_tet_mesh(points, triangles)

        # draw the tet mesh
        # color = [(0,0,0,1)]
        # for i in range(0, len(tet_indices), 4):
        #     tet_points_idx = tet_indices[i:i+4]
        #     tet_points = [tet_mesh_points[i] for i in tet_points_idx]
        #     #draw.draw_points(tet_points, [(255,0,0,1)]*len(all_vertices), [10]*len(all_vertices))
        #     draw.draw_lines([tet_points[0]]*3, tet_points[1:], color*3, [10]*3) # draw from point 0 to every other point (3 times 0, cause line from 0 to the other 3 points)
        #     draw.draw_lines([tet_points[1]]*2, tet_points[2:], color*2, [10]*2)
        #     draw.draw_lines([tet_points[2]], [tet_points[3]], color, [10]) # draw line between the other 2 points

        return tet_mesh_points, tet_indices, surf_points, surf_indices

    def compute_tet_mesh(self, points, triangles):
        triangles = np.array(triangles, dtype=np.uint32).reshape(-1, 3)
        points = np.array(points, dtype=np.float64)

        if self.cleanup_cfg is not None:
            points, triangles, _ = clean_tri_mesh(points, triangles, self.cleanup_cfg)

        if self.voxel_cfg is not None:
            c = self.voxel_cfg
            tet_points, tet_indices, surf_points, surf_indices = voxel_tet_mesh(
                points,
                triangles,
                voxel_size=c.voxel_size,
                resolution=c.resolution,
                conservative=c.conservative,
                snap_to_surface=c.snap_to_surface,
                min_volume_ratio=c.min_volume_ratio,
                snap_rounds=c.snap_rounds,
            )
            print(f"Voxel tet mesh: {tet_points.shape[0]} vertices, {tet_indices.shape[0]} tets.")
            return tet_points, tet_indices.reshape(-1).tolist(), surf_points, surf_indices.reshape(-1).tolist()

        # use Pymesh
        # mesh = pymesh.form_mesh(points, triangles)
        # print("input tri mesh")
        # print(f"#vertices {mesh.num_vertices}, #faces {mesh.num_faces}")

        # # # clean up tri mesh
        # # # mesh, info = pymesh.remove_duplicated_vertices(mesh, tol=0.00005)
        # # # mesh, info = pymesh.collapse_short_edges(mesh,  rel_threshold=0.1,  preserve_feature=True)
        # # # mesh, info = pymesh.remove_isolated_vertices(mesh)
        # # # mesh, info = pymesh.remove_degenerated_triangles(mesh, num_iterations=5)

        # #mesh = self.fix_mesh(mesh, detail="very low") # doesn't work well, idk why... Maybe input mesh is not good enough
        # # print("tri mesh after cleanup: ")
        # # print(f"#vertices {mesh.num_vertices}, #faces {mesh.num_faces}")

        # # from omni.isaac.debug_draw import _debug_draw
        # # draw = _debug_draw.acquire_debug_draw_interface()
        # # for t in range(0, len(triangles.flatten().tolist()), 3):
        # #     tri_points = points[t:t+3]
        # #     draw.draw_lines([tri_points[0]]*2, tri_points[1:], [(255,255,255,0.5)]*2, [10]*2) # draw from point 0 to every other point (3 times 0, cause line from 0 to the other 3 points)
        # #     draw.draw_lines([tri_points[1]], [tri_points[2]], [(255,255,255,0.5)], [10])

        # wildmeshing prints regardless of its log level and writes `__tracked_surface.stl` into the working directory
        # (in get_tet_mesh) -> run it in a temporary working directory with the console output redirected
        with isolate_native_output("wildmeshing", log_dir=self.cfg.get("log_dir")):
            self.tetrahedralizer.set_mesh(points, triangles)
            self.tetrahedralizer.tetrahedralize()
            tet_points, tet_indices, _ = self.tetrahedralizer.get_tet_mesh(
                correct_surface_orientation=True,
                manifold_surface=True,
                use_input_for_wn=False,
            )
            # surface
            surf_points, surf_indices = self.tetrahedralizer.get_tracked_surfaces()
        tet_indices = np.array(tet_indices).flatten().tolist()

        surf_points = surf_points[0]  # surf_points is a list -> in case object consists of multiple surfaces
        surf_indices = np.array(surf_indices).flatten().tolist()
        return tet_points, tet_indices, surf_points, surf_indices

    @staticmethod
    def update_usd_mesh(gprim: UsdGeom.Mesh, surf_points, triangles: list[int]):
        triangles = np.array(triangles).reshape(-1, 3)

        gprim.GetPointsAttr().Set(surf_points)
        gprim.GetFaceVertexCountsAttr().Set(
            [3] * triangles.shape[0]
        )  # how many vertices each face has (-> 3, cause triangles)
        gprim.GetFaceVertexIndicesAttr().Set(triangles)

        # prim.GetNormalsAttr().Set(triangles_orient)
        # prim.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)

        gprim.GetNormalsAttr().Set([])
        gprim.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        # prim.GetSubdivisionSchemeAttr().Set("catmullClark") #"none"

        # set color with per face interpolation for visualizing surface triangles
        colors = [
            (random.uniform(0.0, 0.0), random.uniform(0.0, 1.0), random.uniform(0.0, 1.0))
            for _ in range(triangles.shape[0] * 3)
        ]
        pv_display_color = gprim.CreateDisplayColorPrimvar(
            UsdGeom.Tokens.faceVarying
        )  # UsdGeom.Tokens.faceVarying, default is "vertex"
        # colors = Vt.Vec3fArray([Gf.Vec3f(0.6, 0.6, 0.8)] * surf_points.shape[0])
        colors = Vt.Vec3fArray([Gf.Vec3f(0.6, 0.6, 0.8)] * 3 * triangles.shape[0])  # one color for each vertex
        pv_display_color.Set(colors)  # num_surf_tri * 3

        # set default uv_coor data for texture map
        # for faceVarying interpolation, length equals sum of vertices-per-face (i.e., size of mesh.GetFaceVertexIndicesAttr()).
        uv_coor = np.indices((int(triangles.size), 2)).transpose((1, 2, 0)).reshape((-1, 2))

        pv_api = UsdGeom.PrimvarsAPI(gprim)
        if pv_api.HasPrimvar("st"):
            pv_st = pv_api.GetPrimvar("st")
            # pv.SetInterpolation(UsdGeom.Tokens.faceVarying)
            # if uv_coor.size != pv.Get():
            #     print("primvars:st array has the wrong size - updating it")
            #     pv.Set(uv_coor)
        else:
            # set some values for the uv_coor variable, if no values exist
            pv_st = pv_api.CreatePrimvar(
                "st",
                Sdf.ValueTypeNames.Float2Array,
                # Sdf.ValueTypeNames.TexCoord2fArray,
                UsdGeom.Tokens.faceVarying,
                # UsdGeom.Tokens.uniform,
                uv_coor.size,
            )
        # t = pv_st.GetIndicesAttr().Get()
        # if pv_st.GetIndicesAttr().Get() is None:
        #     t = pv_st.CreateIndicesAttr()
        pv_st.Set(uv_coor)

    @staticmethod
    def update_usd_mesh_with_uipc_surface(prim: Usd.Prim):
        """Method to update render mesh topology based on the surface of the mesh in UIPC.

        Used as a workaround so that textures can be applied to the meshes.
        """
        from uipc.geometry import extract_surface, flip_inward_triangles, label_surface, label_triangle_orient, tetmesh

        tet_points = prim.GetAttribute("tet_points").Get()
        tet_points = np.array(tet_points)

        tet_indices = prim.GetAttribute("tet_indices").Get()
        tet_indices = np.array(tet_indices).reshape(-1, 4)

        # compute mesh
        mesh = tetmesh(tet_points.copy(), tet_indices.copy())
        # enable the contact by labeling the surface
        label_surface(mesh)
        label_triangle_orient(mesh)  # -> only needed when we want to export the mesh with uipc
        # flip the triangles inward for better rendering
        mesh = flip_inward_triangles(mesh)
        surf = extract_surface(mesh)

        surf_points = surf.positions().view().reshape(-1, 3)
        triangles = surf.triangles().topo().view().reshape(-1).tolist()

        # update usd attributes
        attr_tet_surf_points = prim.CreateAttribute("tet_surf_points", Sdf.ValueTypeNames.Vector3fArray)
        attr_tet_surf_points.Set(surf_points)

        attr_tet_surf_indices = prim.CreateAttribute("tet_surf_indices", Sdf.ValueTypeNames.UIntArray)
        attr_tet_surf_indices.Set(triangles)

        # update render mesh
        prim = UsdGeom.Mesh(prim)
        MeshGenerator.update_usd_mesh(prim, surf_points, triangles)
        triangles = np.array(triangles).reshape(-1, 3)
        prim.GetPointsAttr().Set(surf_points)
        prim.GetFaceVertexCountsAttr().Set(
            [3] * triangles.shape[0]
        )  # how many vertices each face has (3, cause triangles)
        prim.GetFaceVertexIndicesAttr().Set(triangles)
        prim.GetNormalsAttr().Set([])  # set to be empty, cause we use catmullClark and this gives us normals
        prim.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        # prim.GetSubdivisionSchemeAttr().Set("catmullClark") #none

        # set color with per face interpolation
        colors = [
            (random.uniform(0.0, 0.0), random.uniform(0.0, 0.75), random.uniform(0.0, 0.75))
            for _ in range(triangles.shape[0] * 3)
        ]
        prim.CreateDisplayColorPrimvar(UsdGeom.Tokens.faceVarying).Set(colors)  # num_surf_tri * 3

        # set uv_coor variable
        uv_coor = np.indices((int(triangles.shape[0] * 1.5), 2)).transpose((1, 2, 0)).reshape((-1, 2))

        pv_api = UsdGeom.PrimvarsAPI(prim)
        if pv_api.HasPrimvar("primvars:st"):
            pv = pv_api.GetPrimvar("primvars:st")
            pv.SetInterpolation(UsdGeom.Tokens.faceVarying)
        else:
            pv = pv_api.CreatePrimvar(
                "primvars:st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying, uv_coor.size
            )
        pv.Set(uv_coor)
