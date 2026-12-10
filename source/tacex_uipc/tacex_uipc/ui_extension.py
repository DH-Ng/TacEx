"""TacEx UIPC extension of the Isaac Sim GUI: precomputes tet meshes and attachment data and stores them in USD."""

import dataclasses
import os
import time
import traceback

import numpy as np
import torch

import omni.ext
import omni.kit.app
import omni.ui as ui
import omni.usd
from isaacsim.gui.components.ui_utils import (
    cb_builder,
    dropdown_builder,
    float_builder,
    get_style,
    int_builder,
    str_builder,
)
from omni.physx import get_physx_interface
from omni.physx.scripts import deformableUtils
from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

from tacex_uipc.objects.constraints.geometric_attachment import compute_attachment_data_geometric
from tacex_uipc.utils import (
    INDENTERS,
    INVERTED_TET_COLOR,
    QUALITY_COLOR_STOPS,
    SCENARIOS,
    DebugDraw,
    MeshGenerator,
    TetMeshCfg,
    TetMeshMetrics,
    TetTestSim,
    TetTestSimCfg,
    TriMeshCleanupCfg,
    VoxelTetMeshCfg,
    clean_tri_mesh,
    compute_tet_mesh_metrics,
    edge_min_values,
    quality_colors,
    tet_quality,
)
from tacex_uipc.utils.create_deformation_vis_material import create_deform_vis_material
from tacex_uipc.utils.deformation_color_bar import DeformationColorBar
from tacex_uipc.utils.deformation_values import (
    COLORMAPS,
    DEFAULT_COLORMAP,
    OVER_RANGE_COLOR,
    colormap_colors,
    compute_residuals_and_magnitudes,
    normalize_deform_values,
)
from tacex_uipc.utils.elastic_field import StableNeoHookeanField
from tacex_uipc.utils.create_surf_triangle_vis_material import (
    add_barycentric_primvar,
    assign_material_to_mesh_with_usd,
    create_surf_tri_vis_material,
)
from tacex_uipc.utils.voxel_tet_mesh import boundary_faces

TET_ATTRIBUTES = {
    "tet_points": Sdf.ValueTypeNames.Vector3fArray,
    "tet_indices": Sdf.ValueTypeNames.UIntArray,
    "tet_surf_points": Sdf.ValueTypeNames.Vector3fArray,
    "tet_surf_indices": Sdf.ValueTypeNames.UIntArray,
}
"""Precomputed tet mesh data on the mesh prim (local frame), used by uipc objects with ``mesh_cfg=None``."""

MESHERS = ["fTetWild (TetMeshCfg)", "Voxel (VoxelTetMeshCfg)"]

PREVIEW_MODES = ["wireframe", "solid"]
PREVIEW_COLORINGS = ["uniform", "quality", "displacement", "energy", "force"]
DEFORMATION_QUANTITIES = {
    # name: (display unit, factor SI -> display unit, min. upper bound of the automatic color range in SI units)
    "displacement": ("mm", 1e3, 1e-6),
    "energy": ("Pa", 1.0, 1e-3),
    "force": ("N", 1.0, 1e-6),
}
"""Colorings of a test simulation, shown as vertex colors or with the deformation vis material."""
DEFORMATION_MATERIAL_PATH = "/Visuals/TacexUipcExtensionDeformationMaterial"
PREVIEW_SURFACE_COLOR = (0.1, 0.9, 0.2)
PREVIEW_SOLID_COLOR = (0.15, 0.5, 0.25)
PREVIEW_SOLID_EDGE_COLOR = (0.01, 0.01, 0.01)
PREVIEW_INTERIOR_COLOR = (1.0, 0.5, 0.0)
PREVIEW_PRIM_PATH = "/Visuals/TacexUipcExtensionTetPreview"
PREVIEW_OTHER_COLOR = (0.18, 0.18, 0.2)

GELPAD_USD = "Sensors/GelSight_Mini/Gelpad.usd"
"""Gelpad of the test simulation, relative to the ``tacex_assets`` data directory (back face at the bottom)."""
MAX_GELPAD_TETS = 100_000
"""Larger gelpads are rejected, the live view would freeze the GUI."""

draw = None
"""DebugDraw of the extension (created on startup)."""


# Any class derived from `omni.ext.IExt` in top level module (defined in `python.modules` of `extension.toml`) will be
# instantiated when extension gets enabled and `on_startup(ext_id)` will be called. Later when extension gets disabled
# on_shutdown() is called.
class TacexIPCExtension(omni.ext.IExt):
    # ext_id is current extension id. It can be used with extension manager to query additional information, like where
    # this extension is located on filesystem.
    def on_startup(self, ext_id):
        print("[tacex_uipc] startup")

        global draw
        draw = DebugDraw("/Visuals/TacexUipcExtension", point_radius=3e-4, line_width=1e-4)

        # drawn separately from the attachment points, so that hiding the preview keeps those
        self._preview_draw: DebugDraw | None = None
        self._preview_root = None  # prim path of the shown preview
        self._preview_count = 0
        self._preview = None
        """Shown tet mesh preview: (mesh prim path, tet points in world frame, tets)."""
        self._hidden_meshes = {}
        """Meshes hidden by the preview: prim path -> previous visibility opinion of the session layer."""
        self._preview_rest = None
        """Rest points for the cut of a deforming preview (``None``: the shown points)."""
        self._preview_other = None
        """Second body of the test simulation: (points in world frame, triangles)."""

        self._sim: TetTestSim | None = None
        self._sim_prim_path = None
        self._sim_gelpad_path = None  # stage prim used as gelpad
        self._sim_stage_id = None
        self._sim_units = 1.0  # meters per stage unit
        self._sim_step_time = 0.0
        self._sim_subscription = None  # app update subscription while the simulation is playing
        self._sim_field: StableNeoHookeanField | None = None  # elastic energy / forces of the deformable body
        self._sim_color_max: dict[str, float] = {}  # running max per quantity (automatic color range)

        self._metrics_window = None
        self._metrics_labels: dict[str, ui.Label] = {}
        self._window = ui.Window(
            "TacEx UIPC Extension", width=500, height=700, dockPreference=ui.DockPreference.RIGHT_BOTTOM
        )

        with self._window.frame:
            with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
                with ui.VStack(height=0, spacing=6):
                    ui.Label("Select a mesh prim (or its parent Xform) and push one of the buttons")
                    self._build_tet_mesh_cfg_frame()

                    ui.Button(
                        "Generate Tet Mesh", height=0, clicked_fn=lambda: self._run(self._generate_tet_mesh)
                    )
                    ui.Button(
                        "Show Metrics",
                        height=0,
                        tooltip="Metrics of the tet mesh stored on the selected mesh",
                        clicked_fn=lambda: self._run(self._show_stored_metrics),
                    )
                    ui.Button(
                        "Remove Tet Mesh Data",
                        height=0,
                        clicked_fn=lambda: self._run(self._remove_tet_data),
                    )
                    self._build_preview_frame()
                    self._build_sim_frame()
                    ui.Button(
                        "Update Surface Mesh",
                        height=0,
                        tooltip=(
                            "Visualization only: replaces the USD mesh with the surface of the tet mesh. Don't save the"
                            " file afterwards, the original geometry would be lost."
                        ),
                        clicked_fn=lambda: self._run(self._update_surf_mesh),
                    )
                    ui.Button(
                        "Create Attachment\n(Select rigid body, then tet mesh, then press button)",
                        height=0,
                        clicked_fn=lambda: self._run(self._create_attachment),
                    )
                    self._status = ui.Label("", word_wrap=True)

    def on_shutdown(self):
        print("[tacex_uipc] shutdown")
        self._hide_preview()
        for window in (self._window, self._metrics_window):
            if window is not None:
                window.destroy()
        self._window = None
        self._metrics_window = None

    """UI Builder Functions"""

    def _build_tet_mesh_cfg_frame(self):
        """Parameters of the tet mesh generation. The defaults are the ones of the config classes."""
        tet, voxel, cleanup = TetMeshCfg(), VoxelTetMeshCfg(), TriMeshCleanupCfg()

        def frame(title):
            return ui.CollapsableFrame(title=title, height=0, style=get_style(), name="groupFrame")

        with ui.VStack(height=0, spacing=5):
            self._mesher = dropdown_builder(
                label="mesher", items=MESHERS, tooltip="Config class used for the tet mesh generation"
            )

            self._tet_frame = frame("TetMeshCfg")
            with self._tet_frame:
                with ui.VStack(height=0, spacing=5):
                    self.stop_quality = int_builder(
                        "stop_quality",
                        default_val=tet.stop_quality,
                        min=1,
                        max=100,
                        tooltip="Max AMIPS energy for stopping mesh optimization. Larger = sooner stopping.",
                    )
                    self.max_its = int_builder(
                        "max_its",
                        default_val=tet.max_its,
                        min=1,
                        max=1000,
                        tooltip="Max number of mesh optimization iterations.",
                    )
                    self.epsilon_r = float_builder(
                        "epsilon_r",
                        default_val=tet.epsilon_r,
                        min=1e-4,
                        max=0.1,
                        step=1e-4,
                        format="%.4f",
                        tooltip=(
                            "Surface envelope relative to the bbox diagonal. Smaller = features are better preserved."
                        ),
                    )
                    self.edge_length_r = float_builder(
                        "edge_length_r",
                        default_val=tet.edge_length_r,
                        min=1e-3,
                        max=1.0,
                        step=1e-3,
                        format="%.4f",
                        tooltip="Target edge length relative to the bbox diagonal. Smaller = denser mesh.",
                    )
                    self.skip_simplify = cb_builder(
                        "skip_simplify",
                        default_val=tet.skip_simplify,
                        tooltip="Skip the simplification of the tri mesh before the tet mesh computation.",
                    )
                    self.coarsen = cb_builder(
                        "coarsen", default_val=tet.coarsen, tooltip="Coarsen the output mesh as much as possible."
                    )
                    self.log_level = int_builder(
                        "log_level",
                        default_val=tet.log_level,
                        min=0,
                        max=6,
                        tooltip="0 = most verbose, 6 = off.",
                    )
                    self.log_dir = str_builder(
                        "log_dir",
                        default_val=tet.log_dir or "",
                        tooltip="Directory for the fTetWild console output. Empty = discard it.",
                    )

            self._voxel_frame = frame("VoxelTetMeshCfg")
            with self._voxel_frame:
                with ui.VStack(height=0, spacing=5):
                    self.voxel_size = float_builder(
                        "voxel_size",
                        default_val=voxel.voxel_size or 0.0,
                        min=0.0,
                        step=1e-3,
                        format="%.6f",
                        tooltip="Voxel edge length in the local frame of the mesh. 0 = None (use resolution).",
                    )
                    self.resolution = int_builder(
                        "resolution",
                        default_val=voxel.resolution,
                        min=1,
                        max=500,
                        tooltip="Number of voxels along the longest axis. Used if voxel_size is 0.",
                    )
                    self.conservative = cb_builder(
                        "conservative",
                        default_val=voxel.conservative,
                        tooltip="Keep all voxels touching the surface, i.e. the tet mesh encloses the mesh.",
                    )
                    self.snap_to_surface = cb_builder(
                        "snap_to_surface",
                        default_val=voxel.snap_to_surface,
                        tooltip="Move the boundary vertices onto the mesh surface.",
                    )
                    self.min_volume_ratio = float_builder(
                        "min_volume_ratio",
                        default_val=voxel.min_volume_ratio,
                        min=0.0,
                        max=1.0,
                        step=0.01,
                        format="%.3f",
                        tooltip="Min tet volume after snapping, relative to an unsnapped tet.",
                    )
                    self.snap_rounds = int_builder(
                        "snap_rounds", default_val=voxel.snap_rounds, min=1, max=100, tooltip="Snapping rounds."
                    )

            with frame("Input mesh cleanup (TriMeshCleanupCfg)"):
                with ui.VStack(height=0, spacing=5):
                    self.cleanup_enabled = cb_builder(
                        "cleanup",
                        default_val=tet.cleanup is not None,
                        tooltip="Clean the tri mesh before tetrahedralization. Unchecked = cleanup=None.",
                    )
                    self.merge_tol_r = float_builder(
                        "merge_tol_r",
                        default_val=cleanup.merge_tol_r,
                        min=0.0,
                        max=1e-2,
                        step=1e-7,
                        format="%.8f",
                        tooltip="Vertex merge tolerance relative to the bbox diagonal.",
                    )
                    self.remove_degenerate = cb_builder(
                        "remove_degenerate",
                        default_val=cleanup.remove_degenerate,
                        tooltip="Remove collapsed, zero area and duplicate faces.",
                    )
                    self.fix_winding = cb_builder(
                        "fix_winding", default_val=cleanup.fix_winding, tooltip="Make the face orientation consistent."
                    )
                    self.fill_holes = cb_builder(
                        "fill_holes", default_val=cleanup.fill_holes, tooltip="Close small holes."
                    )
                    self.remove_small_components_r = float_builder(
                        "remove_small_components_r",
                        default_val=cleanup.remove_small_components_r or 0.0,
                        min=0.0,
                        max=1.0,
                        step=0.01,
                        format="%.3f",
                        tooltip="Remove parts with less than this fraction of the faces of the largest one. 0 = None.",
                    )
                    self.verbose = cb_builder(
                        "verbose", default_val=cleanup.verbose, tooltip="Print a summary of the changes."
                    )

        self._mesher.add_item_changed_fn(lambda *_: self._update_mesher_frames())
        self._update_mesher_frames()

    def _build_preview_frame(self):
        with ui.CollapsableFrame(title="Tet Mesh Preview", height=0, style=get_style(), name="groupFrame"):
            with ui.VStack(height=0, spacing=5):
                self.preview_mode = dropdown_builder(
                    label="mode",
                    items=PREVIEW_MODES,
                    default_val=0,
                    tooltip="wireframe: edges of the tet mesh. solid: shaded surface of the tet mesh.",
                )
                self.preview_coloring = dropdown_builder(
                    label="color",
                    items=PREVIEW_COLORINGS,
                    default_val=0,
                    tooltip=(
                        "quality: color by the mean ratio quality of the tets (1 = regular, 0 = flat). An edge gets the"
                        " color of its worst shown tet. displacement / energy / force: deformation of a test simulation"
                        " (see colormap)."
                    ),
                )
                self._build_quality_legend()
                self._deformation_group = ui.VStack(height=0, spacing=5)
                with self._deformation_group:
                    self.preview_colormap = dropdown_builder(
                        label="colormap",
                        items=list(COLORMAPS),
                        default_val=list(COLORMAPS).index(DEFAULT_COLORMAP),
                        tooltip="viridis is perceptually uniform and readable with color vision deficiencies.",
                    )
                    self.preview_use_material = cb_builder(
                        "unlit material",
                        default_val=False,
                        tooltip=(
                            "Use the deformation vis material: exact colors, independent of the lighting. Its first use"
                            " compiles a shader, which blocks the UI for a while (about 30 s). Unchecked: vertex"
                            " colors, shaded by the lighting."
                        ),
                    )
                    self.preview_per_tet = cb_builder(
                        "energy per tet",
                        default_val=False,
                        tooltip="Solid mode, energy: one value per tet instead of smooth vertex values (keeps peaks).",
                    )
                    self.preview_color_max = float_builder(
                        "color_max",
                        default_val=0.0,
                        min=0.0,
                        max=1e12,
                        step=0.1,
                        format="%.4f",
                        tooltip=(
                            "End of the color map, in mm (displacement), Pa (energy) or N (force). Larger values are"
                            " magenta. 0 = largest value so far in this simulation."
                        ),
                    )
                    self.preview_log_scale = cb_builder(
                        "log scale", default_val=False, tooltip="Logarithmic color mapping (3 decades)."
                    )
                    self._color_bar = DeformationColorBar()
                self.preview_max_quality = float_builder(
                    "max_quality",
                    default_val=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    format="%.2f",
                    tooltip="Only show tets with at most this quality, e.g. to find bad tets inside of the mesh.",
                )
                self.preview_solid_edges = cb_builder(
                    "edges on solid", default_val=True, tooltip="Solid mode: draw the triangle edges on the surface."
                )
                self.preview_interior = cb_builder(
                    "interior edges",
                    default_val=False,
                    tooltip="Wireframe mode: also draw the edges inside of the tet mesh (orange), not only on its surface.",
                )
                self.preview_hide_mesh = cb_builder(
                    "hide USD mesh", default_val=True, tooltip="Hide the USD mesh while the preview is shown."
                )
                self.preview_cut_axis = dropdown_builder(
                    label="cut_axis", items=["x", "y", "z"], default_val=0, tooltip="World axis of the cut."
                )
                self.preview_cut = float_builder(
                    "cut",
                    default_val=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    format="%.2f",
                    tooltip="Only show tets up to this fraction of the extent along cut_axis (drag to look inside).",
                )
                for model in (
                    self.preview_solid_edges,
                    self.preview_interior,
                    self.preview_hide_mesh,
                    self.preview_cut,
                    self.preview_max_quality,
                    self.preview_color_max,
                    self.preview_log_scale,
                    self.preview_per_tet,
                    self.preview_use_material,
                ):
                    model.add_value_changed_fn(lambda *_: self._run(self._update_preview))
                for model in (self.preview_mode, self.preview_coloring, self.preview_colormap, self.preview_cut_axis):
                    model.add_item_changed_fn(lambda *_: self._run(self._update_preview))
                ui.Button(
                    "Show Preview",
                    height=0,
                    tooltip="Preview of the tet mesh stored on the selected mesh",
                    clicked_fn=lambda: self._run(self._show_preview),
                )
                ui.Button("Hide Preview", height=0, clicked_fn=lambda: self._run(self._hide_preview))

    def _build_sim_frame(self):
        cfg = TetTestSimCfg()
        with ui.CollapsableFrame(title="Test Simulation", height=0, style=get_style(), name="groupFrame"):
            with ui.VStack(height=0, spacing=5):
                self.sim_scenario = dropdown_builder(
                    label="scenario",
                    items=list(SCENARIOS),
                    default_val=SCENARIOS.index(cfg.scenario),
                    tooltip=(
                        "drop: the selected mesh falls onto the ground. indenter: a rigid indenter presses onto it,"
                        " its bottom is fixed. gelpad: it is pressed as rigid body onto a gelpad."
                    ),
                )

                def number(label, value, tooltip, minimum=0.0, step=0.1, fmt="%.3f"):
                    return float_builder(
                        label, default_val=value, min=minimum, max=1e9, step=step, format=fmt, tooltip=tooltip
                    )

                self.sim_youngs = number(
                    "youngs_modulus [MPa]", cfg.youngs_modulus, "Of the deformable body.", 1e-4, 0.01, "%.4f"
                )
                self.sim_poisson = number("poisson_rate", cfg.poisson_rate, "Below 0.5.", 0.0, 0.01)
                self.sim_density = number("mass_density [kg/m^3]", cfg.mass_density, "", 1.0, 10.0, "%.1f")
                self.sim_dt = number("dt [s]", cfg.dt, "Time step, one per UI frame.", 1e-4, 0.001, "%.4f")
                self.sim_d_hat = number("d_hat [mm]", cfg.d_hat * 1e3, "Contact distance.", 1e-3, 0.01)
                self.sim_friction = number("friction", cfg.friction, "Friction ratio.", 0.0, 0.05)
                self.sim_resistance = number(
                    "contact_resistance [GPa]", cfg.contact_resistance, "", 1e-3, 0.5, "%.3f"
                )
                self.sim_max_frames = int_builder(
                    "max_frames", default_val=300, min=1, max=100000, tooltip="The simulation pauses at this frame."
                )

                self._sim_drop_group = ui.VStack(height=0, spacing=5)
                with self._sim_drop_group:
                    self.sim_drop_height = number("drop_height [mm]", cfg.drop_height * 1e3, "Above the ground.")
                self._sim_indenter_group = ui.VStack(height=0, spacing=5)
                with self._sim_indenter_group:
                    self.sim_indenter = dropdown_builder(
                        label="indenter", items=list(INDENTERS), default_val=INDENTERS.index(cfg.indenter)
                    )
                    self.sim_indenter_size = number(
                        "indenter_size [mm]",
                        cfg.indenter_size * 1e3,
                        "Sphere diameter / plate edge length.",
                        0.1,
                    )
                self._sim_press_group = ui.VStack(height=0, spacing=5)
                with self._sim_press_group:
                    self.sim_depth = number("depth [mm]", cfg.depth * 1e3, "Indentation depth.")
                    self.sim_press_time = number("press_time [s]", cfg.press_time, "Duration of the pressing.", 0.01)
                self._sim_gelpad_group = ui.VStack(height=0, spacing=5)
                with self._sim_gelpad_group:
                    self.sim_gelpad = str_builder(
                        "gelpad",
                        default_val=_default_gelpad(),
                        tooltip=(
                            "USD file, or path of a mesh prim of the stage with precomputed tet mesh. A file without one is"
                            " tetrahedralized with the default TetMeshCfg. The back face of the gelpad has to be flat and,"
                            " after the rotation, point down (-z)."
                        ),
                    )
                    with ui.HStack(height=0, spacing=5):
                        ui.Button("Use selected prim", clicked_fn=lambda: self._run(self._use_selected_gelpad))
                        ui.Button("Default gelpad", clicked_fn=lambda: self.sim_gelpad.set_value(_default_gelpad()))
                    self.sim_gelpad_rotation = [
                        number(
                            f"gelpad rotation {axis} [deg]",
                            0.0,
                            "Rotation about the center of the gelpad, applied in the order x, y, z.",
                            -360.0,
                            1.0,
                            "%.1f",
                        )
                        for axis in "xyz"
                    ]
                    self.sim_flip_object = cb_builder(
                        "flip object",
                        default_val=cfg.flip_object,
                        tooltip="Rotate the object by 180 deg, so that a feature pointing up faces the gelpad.",
                    )

                with ui.HStack(height=0, spacing=5):
                    ui.Button("Start", clicked_fn=lambda: self._run(self._start_sim))
                    ui.Button("Pause / Resume", clicked_fn=lambda: self._run(self._toggle_sim_pause))
                    ui.Button("Step", clicked_fn=lambda: self._run(self._step_sim_once))
                    ui.Button("Stop", clicked_fn=lambda: self._run(self._stop_sim))

        self.sim_scenario.add_item_changed_fn(lambda *_: self._update_sim_groups())
        self._update_sim_groups()

    def _use_selected_gelpad(self) -> str:
        prim = _get_mesh_prim(get_selected_prim_path())
        _get_tet_data(prim)  # fails without tet mesh
        self.sim_gelpad.set_value(str(prim.GetPath()))
        return f"Gelpad: {prim.GetPath()}. Now select the object and press Start."

    def _update_sim_groups(self):
        scenario = self._sim_scenario_name()
        self._sim_drop_group.visible = scenario == "drop"
        self._sim_indenter_group.visible = scenario == "indenter"
        self._sim_press_group.visible = scenario != "drop"
        self._sim_gelpad_group.visible = scenario == "gelpad"

    def _sim_scenario_name(self) -> str:
        return SCENARIOS[self.sim_scenario.get_item_value_model().get_value_as_int()]

    def _sim_cfg(self) -> TetTestSimCfg:
        """Settings of the test simulation with the values of the UI."""
        return TetTestSimCfg(
            scenario=self._sim_scenario_name(),
            youngs_modulus=self.sim_youngs.get_value_as_float(),
            poisson_rate=self.sim_poisson.get_value_as_float(),
            mass_density=self.sim_density.get_value_as_float(),
            dt=self.sim_dt.get_value_as_float(),
            d_hat=self.sim_d_hat.get_value_as_float() * 1e-3,
            friction=self.sim_friction.get_value_as_float(),
            contact_resistance=self.sim_resistance.get_value_as_float(),
            drop_height=self.sim_drop_height.get_value_as_float() * 1e-3,
            indenter=INDENTERS[self.sim_indenter.get_item_value_model().get_value_as_int()],
            indenter_size=self.sim_indenter_size.get_value_as_float() * 1e-3,
            depth=self.sim_depth.get_value_as_float() * 1e-3,
            press_time=self.sim_press_time.get_value_as_float(),
            flip_object=self.sim_flip_object.get_value_as_bool(),
        )

    def _build_quality_legend(self):
        entries = [(f"{quality:g}", color) for quality, color in QUALITY_COLOR_STOPS]
        entries[-1] = (f">= {entries[-1][0]}", entries[-1][1])
        entries.append(("inverted", INVERTED_TET_COLOR))
        self._quality_legend = ui.HStack(height=0, spacing=12)
        with self._quality_legend:
            ui.Label("quality colors", width=0)
            for text, (r, g, b) in entries:
                abgr = 0xFF000000 | int(255 * b) << 16 | int(255 * g) << 8 | int(255 * r)
                ui.Label(text, width=0, style={"color": abgr})
        self._quality_legend.visible = False

    def _update_mesher_frames(self):
        is_voxel = self._selected_mesher() == 1
        self._tet_frame.visible = not is_voxel
        self._voxel_frame.visible = is_voxel

    def _selected_mesher(self) -> int:
        return self._mesher.get_item_value_model().get_value_as_int()

    def _mesh_cfg(self) -> TetMeshCfg | VoxelTetMeshCfg:
        """Config of the selected mesher with the values of the UI."""
        cleanup = None
        if self.cleanup_enabled.get_value_as_bool():
            cleanup = TriMeshCleanupCfg(
                merge_tol_r=self.merge_tol_r.get_value_as_float(),
                remove_degenerate=self.remove_degenerate.get_value_as_bool(),
                fix_winding=self.fix_winding.get_value_as_bool(),
                fill_holes=self.fill_holes.get_value_as_bool(),
                remove_small_components_r=self.remove_small_components_r.get_value_as_float() or None,
                verbose=self.verbose.get_value_as_bool(),
            )
        if self._selected_mesher() == 1:
            return VoxelTetMeshCfg(
                voxel_size=self.voxel_size.get_value_as_float() or None,
                resolution=self.resolution.get_value_as_int(),
                conservative=self.conservative.get_value_as_bool(),
                snap_to_surface=self.snap_to_surface.get_value_as_bool(),
                min_volume_ratio=self.min_volume_ratio.get_value_as_float(),
                snap_rounds=self.snap_rounds.get_value_as_int(),
                cleanup=cleanup,
            )
        return TetMeshCfg(
            stop_quality=self.stop_quality.get_value_as_int(),
            max_its=self.max_its.get_value_as_int(),
            epsilon_r=self.epsilon_r.get_value_as_float(),
            edge_length_r=self.edge_length_r.get_value_as_float(),
            skip_simplify=self.skip_simplify.get_value_as_bool(),
            coarsen=self.coarsen.get_value_as_bool(),
            log_level=self.log_level.get_value_as_int(),
            log_dir=self.log_dir.get_value_as_string().strip() or None,
            cleanup=cleanup,
        )

    def _show_metrics_window(self, title: str, rows: list[tuple[str, str]]):
        """(Re-)builds the metrics window with one line per (name, value)."""
        if self._metrics_window is None:
            self._metrics_window = ui.Window("TacEx Tet Mesh Metrics", width=480, height=560)
        self._metrics_labels = {}
        with self._metrics_window.frame:
            with ui.ScrollingFrame():
                with ui.VStack(height=0, spacing=4):
                    ui.Label(title, word_wrap=True)
                    ui.Spacer(height=4)
                    for name, value in rows:
                        if value == "":  # section header
                            ui.Spacer(height=4)
                            ui.Label(name, style={"color": 0xFFFFC080})
                            continue
                        with ui.HStack(height=0):
                            ui.Label(name, width=ui.Percent(55))
                            self._metrics_labels[name] = ui.Label(value)
        self._metrics_window.visible = True

    """Button callbacks"""

    def _run(self, action):
        """Runs a button callback and shows its result or error."""
        try:
            self._status.text = action() or ""
        except Exception as err:
            traceback.print_exc()
            self._status.text = f"Error: {err}"

    def _generate_tet_mesh(self) -> str:
        """Computes a tet mesh for the selected USD tri mesh and stores it on the mesh prim."""
        prim = _get_mesh_prim(get_selected_prim_path())
        cfg = self._mesh_cfg()

        mesh_gen = MeshGenerator(cfg)
        start = time.perf_counter()
        tet_points, tet_indices, surf_points, surf_indices = mesh_gen.generate_tet_mesh_for_prim(UsdGeom.Mesh(prim))
        duration = time.perf_counter() - start

        # Don't save transformed points: the transformation happens during the scene creation
        _create_tet_data_attributes(prim, tet_points, tet_indices, surf_points, surf_indices)

        self._show_metrics(prim, source=f"generated with {type(cfg).__name__} in {duration:.2f} s", cfg=cfg)
        self._show_preview(prim)
        return f"Tet mesh stored on {prim.GetPath()}. Save the USD file to keep it."

    def _show_stored_metrics(self) -> str:
        prim = _get_mesh_prim(get_selected_prim_path())
        self._show_metrics(prim, source="stored tet mesh data")
        return ""

    def _show_metrics(self, prim: Usd.Prim, source: str, cfg=None):
        metrics = compute_prim_tet_mesh_metrics(prim)
        rows = format_metrics(metrics)
        if cfg is not None:
            rows.append(("Config", ""))
            for field in dataclasses.fields(cfg):
                if field.name != "cleanup":
                    rows.append((field.name, str(getattr(cfg, field.name))))
            rows.append(("cleanup", "enabled" if cfg.cleanup is not None else "None"))
        self._show_metrics_window(f"{prim.GetPath()}\n{source}", rows)

    def _start_sim(self) -> str:
        """(Re-)starts a test simulation of the tet mesh stored on the selected mesh."""
        # the mesh of the running simulation, if nothing is selected anymore
        path = get_selected_prim_path()
        if path is None or path.startswith("/Visuals/"):  # e.g. a preview mesh clicked in the viewport
            path = self._sim_prim_path
        prim = _get_mesh_prim(path)
        tet_points, tet_indices = _get_tet_data(prim)
        cfg = self._sim_cfg()
        stage = prim.GetStage()
        units = UsdGeom.GetStageMetersPerUnit(stage)
        points = _to_world(prim, tet_points) * units
        tets = tet_indices.reshape(-1, 4)

        gelpad = gelpad_path = None
        if cfg.scenario == "gelpad":
            source = self.sim_gelpad.get_value_as_string().strip()
            gel_points, gel_tets, gelpad_path = _load_gelpad(source, stage)
            if gelpad_path == prim.GetPath():
                raise ValueError("The selected object is the gelpad, select the object to press onto it.")
            if len(gel_tets) > MAX_GELPAD_TETS:
                raise ValueError(f"The gelpad has {len(gel_tets)} tets, at most {MAX_GELPAD_TETS} are supported.")
            rotation = [model.get_value_as_float() for model in self.sim_gelpad_rotation]
            gel_points = _rotate_about_center(gel_points, rotation)
            # the gelpad lies on the ground (z = 0) below the object, the simulation moves the object onto it
            center = 0.5 * (points.min(axis=0) + points.max(axis=0))
            gel_center = 0.5 * (gel_points.min(axis=0) + gel_points.max(axis=0))
            offset = center - gel_center
            offset[2] = -gel_points[:, 2].min()
            gelpad = (gel_points + offset, gel_tets)

        self._hide_preview()
        self._sim = TetTestSim(cfg, points, tets, other=gelpad)
        self._sim_prim_path = prim.GetPath()
        self._sim_gelpad_path = gelpad_path
        self._sim_stage_id = stage.GetRootLayer().identifier
        self._sim_units = units
        self._sim_step_time = 0.0
        self._new_preview_root()
        self._preview_rest = self._sim.rest_points / units
        self._sim_field = StableNeoHookeanField(
            self._sim.rest_points, self._sim.tets, cfg.youngs_modulus * 1e6, cfg.poisson_rate
        )
        self._sim_color_max = {}
        self._preview = (prim.GetPath(), self._preview_rest, self._sim.tets)
        self._update_sim_view()
        self._set_sim_playing(True)
        return self._sim_status()

    def _toggle_sim_pause(self) -> str:
        if self._sim is None:
            raise ValueError("No test simulation, press Start.")
        playing = self._sim_subscription is None
        if playing and self._sim.frame >= self.sim_max_frames.get_value_as_int():
            raise ValueError("max_frames reached, increase it or press Start again.")
        self._set_sim_playing(playing)
        return self._sim_status()

    def _step_sim_once(self) -> str:
        if self._sim is None:
            raise ValueError("No test simulation, press Start.")
        self._set_sim_playing(False)
        return self._advance_sim()

    def _stop_sim(self) -> str:
        """Stops the test simulation and shows the rest shape again."""
        if self._sim is None:
            return ""
        stage = omni.usd.get_context().get_stage()
        path = self._sim_prim_path
        self._hide_preview()
        prim = stage.GetPrimAtPath(path)
        if _exists(stage, path):
            self._show_preview(prim)
        return "Test simulation stopped."

    def _set_sim_playing(self, playing: bool):
        if not playing:
            self._sim_subscription = None
        elif self._sim_subscription is None:
            stream = omni.kit.app.get_app().get_update_event_stream()
            self._sim_subscription = stream.create_subscription_to_pop(
                lambda _: self._run(self._on_sim_update), name="tacex_uipc_test_sim"
            )

    def _on_sim_update(self) -> str:
        if self._sim_subscription is None:
            return self._status.text
        status = self._advance_sim()
        if self._sim is not None and self._sim.frame >= self.sim_max_frames.get_value_as_int():
            self._set_sim_playing(False)
            status = self._sim_status()
        return status

    def _advance_sim(self) -> str:
        """Simulates one time step and shows it."""
        stage = omni.usd.get_context().get_stage()
        if stage.GetRootLayer().identifier != self._sim_stage_id or not _exists(stage, self._sim_prim_path):
            self._hide_preview()
            return "Test simulation stopped: the simulated prim is gone."
        try:
            start = time.perf_counter()
            self._sim.step()
            self._sim_step_time = time.perf_counter() - start
            self._update_sim_view()
        except Exception:
            self._hide_preview()
            raise
        return self._sim_status()

    def _update_sim_view(self):
        units = self._sim_units
        self._preview = (self._sim_prim_path, self._sim.points / units, self._sim.tets)
        other = self._sim.other_surface
        self._preview_other = None if other is None else (other[0] / units, other[1])
        self._update_preview()

    def _sim_status(self) -> str:
        sim = self._sim
        if sim is None:
            return ""
        points = sim.points
        quality = tet_quality(points, sim.tets)
        displacement = np.linalg.norm(points - sim.rest_points, axis=1).max()
        state = "running" if self._sim_subscription is not None else "paused"
        return (
            f"{sim.cfg.scenario} {state}: frame {sim.frame}, t = {sim.time:.2f} s\nmin quality {quality.min():.3f},"
            f" inverted tets {int((quality <= 0).sum())}, max displacement {displacement * 1e3:.3f} mm, step"
            f" {self._sim_step_time * 1e3:.0f} ms"
        )

    def _close_sim(self):
        self._sim_subscription = None
        if self._sim is not None:
            self._sim.close()
            self._sim = self._sim_field = None

    def _show_preview(self, prim: Usd.Prim | None = None) -> str:
        """Draws the tet mesh stored on the (selected) mesh prim."""
        if prim is None:
            prim = _get_mesh_prim(get_selected_prim_path())
        tet_points, tet_indices = _get_tet_data(prim)
        self._hide_preview()
        self._new_preview_root()
        self._preview = (prim.GetPath(), _to_world(prim, tet_points), tet_indices.reshape(-1, 4))
        return self._update_preview()

    def _new_preview_root(self):
        """New prim path for the next preview.

        Removing prims and creating new ones at the same paths within one frame can hang the renderer.
        """
        self._preview_count += 1
        self._preview_root = f"{PREVIEW_PRIM_PATH}/preview_{self._preview_count}"
        self._preview_draw = DebugDraw(self._preview_root)

    def _update_preview(self) -> str:
        """Redraws the shown preview with the current preview settings."""
        coloring = PREVIEW_COLORINGS[self.preview_coloring.get_item_value_model().get_value_as_int()]
        by_quality = coloring == "quality"
        self._quality_legend.visible = by_quality
        self._deformation_group.visible = coloring in DEFORMATION_QUANTITIES
        if coloring in DEFORMATION_QUANTITIES and self._sim is None:
            self._color_bar.clear(f"Start a test simulation to see the {coloring}.")
        if self._preview is None:
            return ""
        path, points, tets = self._preview
        stage = omni.usd.get_context().get_stage()
        if not _exists(stage, path):  # e.g. another stage was opened
            self._close_sim()
            self._restore_meshes(stage)
            self._preview = self._preview_rest = self._preview_other = None
            return ""

        axis = self.preview_cut_axis.get_item_value_model().get_value_as_int()
        # cut w.r.t. the rest shape, so that the shown tets of a deforming mesh don't change
        cut_points = points if self._preview_rest is None else self._preview_rest
        coords = cut_points[tets, axis].mean(axis=1)
        lo, hi = cut_points[:, axis].min(), cut_points[:, axis].max()
        cut = self.preview_cut.get_value_as_float()
        keep = np.ones(len(tets), dtype=bool) if cut >= 1.0 else coords <= lo + cut * (hi - lo)
        quality = tet_quality(points, tets)
        max_quality = self.preview_max_quality.get_value_as_float()
        if max_quality < 1.0:
            keep &= quality <= max_quality
        shown, quality = tets[keep], quality[keep]

        solid = PREVIEW_MODES[self.preview_mode.get_item_value_model().get_value_as_int()] == "solid"
        faces, face_tets = boundary_faces(shown, return_tet_ids=True)
        surface = _unique_edges(faces, [[0, 1], [1, 2], [2, 0]])
        if not solid:
            edges, colors = surface, [PREVIEW_SURFACE_COLOR] * len(surface)
        elif self.preview_solid_edges.get_value_as_bool():
            edges, colors = surface, [PREVIEW_SOLID_EDGE_COLOR] * len(surface)
        else:
            edges, colors = surface[:0], []
        if not solid and self.preview_interior.get_value_as_bool():
            all_edges = _unique_edges(shown, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
            keys = all_edges[:, 0] * len(points) + all_edges[:, 1]
            interior = all_edges[~np.isin(keys, surface[:, 0] * len(points) + surface[:, 1])]
            edges = np.vstack([surface, interior])
            colors = colors + [PREVIEW_INTERIOR_COLOR] * len(interior)

        face_colors = [PREVIEW_SOLID_COLOR]
        if by_quality:
            face_colors = quality_colors(quality[face_tets])
            if not solid:  # on a solid surface the edges stay dark
                colors = quality_colors(edge_min_values(shown, quality, edges))

        values = face_values = None  # normalized, per tet vertex / per surface triangle
        per_tet = False
        colormap = list(COLORMAPS)[self.preview_colormap.get_item_value_model().get_value_as_int()]
        self._color_bar.set_colormap(colormap)
        if coloring in DEFORMATION_QUANTITIES and self._sim is not None:
            per_tet = solid and coloring == "energy" and self.preview_per_tet.get_value_as_bool()
            values = self._deformation_values(coloring, per_tet)
            if per_tet:
                face_values = values[np.flatnonzero(keep)[face_tets]]
            elif solid:
                face_values = values[np.unique(faces)]
            if not solid:
                colors = colormap_colors(values[edges].mean(axis=1), colormap, OVER_RANGE_COLOR)
            elif self.preview_solid_edges.get_value_as_bool():
                colors = [PREVIEW_SOLID_EDGE_COLOR] * len(edges)

        width = 2.5e-3 * float(np.linalg.norm(np.ptp(points, axis=0)))
        # session layer: the preview is never saved into the USD file
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            # empty parts are removed: the renderer keeps showing the old geometry of an emptied prim
            if solid and len(faces) > 0:
                path_surface = f"{self._preview_root}/surface"
                material_values = None
                interpolation = None
                if face_values is not None:
                    if self.preview_use_material.get_value_as_bool():
                        material_values = face_values
                    else:
                        face_colors = _srgb_to_linear(colormap_colors(face_values, colormap, OVER_RANGE_COLOR))
                        if not per_tet:
                            interpolation = UsdGeom.Tokens.vertex
                _define_preview_surface(stage, path_surface, points, faces, face_colors, interpolation)
                _set_deformation_material(stage, path_surface, material_values, per_tet, colormap)
            else:
                stage.RemovePrim(f"{self._preview_root}/surface")
            if len(edges) > 0:
                self._preview_draw.set_lines(points[edges[:, 0]], points[edges[:, 1]], colors=colors, sizes=width)
            else:
                self._preview_draw.clear_lines()
                stage.RemovePrim(f"{self._preview_root}/lines")
            if self._preview_other is not None:
                _define_preview_surface(
                    stage, f"{self._preview_root}/other", *self._preview_other, [PREVIEW_OTHER_COLOR]
                )
        # on the gelpad the selected mesh is shown as the (moving) second body
        on_gelpad = self._sim is not None and self._sim.cfg.scenario == "gelpad"
        if on_gelpad or self.preview_hide_mesh.get_value_as_bool():
            self._hide_mesh(stage, path)
        else:
            self._restore_meshes(stage, [path])
        # the gelpad of the stage is shown by the (deforming) preview instead
        if on_gelpad and self._sim_gelpad_path is not None:
            self._hide_mesh(stage, self._sim_gelpad_path)
        worst = f", min quality {quality.min():.3f}" if len(quality) else ""
        return f"Preview of {path}: {len(shown)} of {len(tets)} tets{worst}."

    def _deformation_values(self, quantity: str, per_tet: bool = False) -> np.ndarray:
        """Normalized deformation of the simulated body, per tet vertex or per tet (``per_tet``, energy only).

        Values above the range are larger than 1.
        """
        sim = self._sim
        points = sim.points
        if quantity == "displacement":
            if sim.cfg.scenario == "drop":  # without the rigid motion of the falling body
                values = torch.as_tensor(compute_residuals_and_magnitudes(sim.rest_points, points)[1])
            else:
                values = torch.as_tensor(np.linalg.norm(points - sim.rest_points, axis=1))
        else:
            state = self._sim_field.compute(points)
            if per_tet:
                values = state.tet_energy_density.clamp_min(0.0)
            else:
                values = state.energy_density if quantity == "energy" else state.forces.norm(dim=-1)

        unit, factor, floor = DEFORMATION_QUANTITIES[quantity]
        upper = self.preview_color_max.get_value_as_float() / factor
        if upper <= 0.0:
            # largest value so far, so that the colors don't rescale from frame to frame
            key = f"{quantity}_tet" if per_tet else quantity
            upper = max(float(values.max()), self._sim_color_max.get(key, floor))
            self._sim_color_max[key] = upper
        log_scale = self.preview_log_scale.get_value_as_bool()
        self._color_bar.update(f"{quantity} [{unit}]", upper * factor, log_scale=log_scale)
        normalized = normalize_deform_values(
            values, value_range=(0.0, upper), log_scale=log_scale, clip_max=2.0
        )
        return normalized.cpu().numpy()

    def _hide_preview(self) -> str:
        """Removes the preview (also stops a test simulation)."""
        self._close_sim()
        stage = omni.usd.get_context().get_stage()
        if stage is not None and self._preview is not None:
            self._clear_preview(stage)
        if stage is not None:
            self._restore_meshes(stage)
        self._preview = self._preview_rest = self._preview_other = None
        return ""

    def _clear_preview(self, stage: Usd.Stage):
        # remove the prims: the renderer keeps showing the old lines of an emptied curves prim
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            self._preview_draw.clear_lines()
            stage.RemovePrim(self._preview_root)

    def _hide_mesh(self, stage: Usd.Stage, path):
        if path in self._hidden_meshes or not stage.GetPrimAtPath(path):
            return
        spec = stage.GetSessionLayer().GetAttributeAtPath(path.AppendProperty("visibility"))
        self._hidden_meshes[path] = spec.default if spec else None
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            UsdGeom.Imageable(stage.GetPrimAtPath(path)).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)

    def _restore_meshes(self, stage: Usd.Stage, paths=None):
        """Shows hidden meshes again (all of them if ``paths`` is ``None``)."""
        for path in list(self._hidden_meshes) if paths is None else paths:
            if path not in self._hidden_meshes:
                continue
            previous = self._hidden_meshes.pop(path)
            prim = stage.GetPrimAtPath(path)
            if not prim:
                continue
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                if previous is None:
                    prim.RemoveProperty("visibility")
                else:
                    prim.GetAttribute("visibility").Set(previous)

    def _remove_tet_data(self) -> str:
        prim = _get_mesh_prim(get_selected_prim_path())
        self._hide_preview()
        removed = [name for name in TET_ATTRIBUTES if prim.HasAttribute(name) and prim.RemoveProperty(name)]
        remaining = [name for name in TET_ATTRIBUTES if prim.GetAttribute(name).HasAuthoredValue()]
        if remaining:
            return (
                f"{', '.join(remaining)} on {prim.GetPath()} come from a referenced file (or another layer). Open that"
                " file to remove them."
            )
        if not removed:
            return f"{prim.GetPath()} has no tet mesh data."
        return f"Removed tet mesh data of {prim.GetPath()}. Save the USD file to keep the change."

    def _update_surf_mesh(self) -> str:
        """Replaces the USD mesh with the stored surface of the tet mesh and visualizes its triangles."""
        prim = _get_mesh_prim(get_selected_prim_path())
        surf_points = prim.GetAttribute("tet_surf_points").Get()
        surf_indices = prim.GetAttribute("tet_surf_indices").Get()
        if not surf_points or not surf_indices:
            raise ValueError(f"No tet mesh data on {prim.GetPath()}, generate a tet mesh first.")

        self._hide_preview()
        gprim = UsdGeom.Mesh(prim)
        MeshGenerator.update_usd_mesh(gprim, surf_points=surf_points, triangles=np.array(surf_indices))
        add_barycentric_primvar(gprim)
        material = create_surf_tri_vis_material("/Materials/TriangleOutlineMat")
        assign_material_to_mesh_with_usd(gprim, material)
        return f"Replaced the geometry of {prim.GetPath()} with the tet mesh surface. Don't save the USD file."

    def _create_attachment(self) -> str:
        paths = get_selected_prim_paths()
        if len(paths) != 2:
            raise ValueError("Select exactly two prims: first the rigid body, then the tet mesh.")
        isaac_mesh_path = paths[0]
        tet_prim = _get_mesh_prim(paths[1])
        tet_points, tet_indices = _get_tet_data(tet_prim)

        # convert to world coordinates
        world_tet_points = _to_world(tet_prim, tet_points)

        # disable collision of the mesh that should be simulated by uipc -> otherwise raycasts only detect the tet mesh
        collision_enabled = tet_prim.GetAttribute("physics:collisionEnabled")
        if collision_enabled:
            collision_enabled.Set(False)

        attachment_offsets, idx, _, attachment_points_positions, obj_pos = compute_attachment_data_geometric(
            isaac_mesh_path,
            world_tet_points,
            tet_indices,  # same as the runtime default
        )
        _create_attachment_data_attributes(tet_prim, attachment_offsets, idx)

        # draw attachment data
        draw.draw_points(attachment_points_positions, colors=(1.0, 0.0, 0.0))  # the attachment points
        centers = np.repeat(
            np.asarray(obj_pos, dtype=np.float64).reshape(1, 3), len(attachment_points_positions), axis=0
        )
        draw.draw_lines(centers, attachment_points_positions, colors=(1.0, 1.0, 0.0))

        get_physx_interface().release_physics_objects()
        return f"Stored {len(idx)} attachment points on {tet_prim.GetPath()}. Save the USD file to keep them."


"""Helper Functions"""


def get_selected_prim_path():
    """Return the path of the first selected prim"""
    paths = get_selected_prim_paths()
    return None if not paths else paths[0]


def get_selected_prim_paths():
    """Return the paths of the selected prims"""
    return omni.usd.get_context().get_selection().get_selected_prim_paths()


def _get_mesh_prim(path: str | None) -> Usd.Prim:
    """The prim at ``path`` if it is a mesh, otherwise its first descendant mesh."""
    if path is None:
        raise ValueError("No prim selected.")
    root = omni.usd.get_context().get_stage().GetPrimAtPath(path)
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Mesh):
            return prim
    raise ValueError(f"No USD mesh found at {path}.")


def _get_tet_data(prim: Usd.Prim) -> tuple[np.ndarray, np.ndarray]:
    """Stored tet points (local frame) and tet indices."""
    tet_points = prim.GetAttribute("tet_points").Get()
    tet_indices = prim.GetAttribute("tet_indices").Get()
    if not tet_points or not tet_indices:
        raise ValueError(f"No tet mesh data on {prim.GetPath()}, generate a tet mesh first.")
    return np.array(tet_points, dtype=np.float64), np.array(tet_indices, dtype=np.int64)


def _default_gelpad() -> str:
    # imported here: a module level import would be circular
    from tacex_assets import TACEX_ASSETS_DATA_DIR

    return f"{TACEX_ASSETS_DATA_DIR}/{GELPAD_USD}"


def _load_tet_mesh(usd_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Points (world frame, in m) and tets of a USD file.

    Uses the first precomputed tet mesh. Without one, the first mesh is tetrahedralized with the default
    :class:`TetMeshCfg`.
    """
    stage = Usd.Stage.Open(usd_path)
    if stage is None:
        raise ValueError(f"Could not open {usd_path}.")
    meshes = [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)]
    if not meshes:
        raise ValueError(f"No mesh in {usd_path}.")
    prim = next((p for p in meshes if p.GetAttribute("tet_points").HasAuthoredValue()), None)
    if prim is not None:
        tet_points, tet_indices = _get_tet_data(prim)
    else:
        prim = meshes[0]
        tet_points, tet_indices, _, _ = MeshGenerator(TetMeshCfg()).generate_tet_mesh_for_prim(UsdGeom.Mesh(prim))
        tet_points, tet_indices = np.array(tet_points, dtype=np.float64), np.array(tet_indices, dtype=np.int64)
    points = _to_world(prim, tet_points) * UsdGeom.GetStageMetersPerUnit(stage)
    return points, tet_indices.reshape(-1, 4)


def _load_gelpad(source: str, stage: Usd.Stage) -> tuple[np.ndarray, np.ndarray, Sdf.Path | None]:
    """Tet mesh of the gelpad.

    Args:
        source: Path of a prim of ``stage`` (the mesh or a parent of it), or a USD file.
        stage: The current stage.

    Returns:
        Points (world frame, in m), tets and the path of the used mesh prim of the stage (``None`` for a file).
    """
    if Sdf.Path.IsValidPathString(source) and _exists(stage, source):
        prim = _get_mesh_prim(source)
        tet_points, tet_indices = _get_tet_data(prim)
        points = _to_world(prim, tet_points) * UsdGeom.GetStageMetersPerUnit(stage)
        return points, tet_indices.reshape(-1, 4), prim.GetPath()
    if "://" not in source and not os.path.isfile(source):
        raise ValueError(f"Gelpad '{source}' is neither a prim of the stage nor a file.")
    return *_load_tet_mesh(source), None


def _rotate_about_center(points: np.ndarray, degrees: list[float]) -> np.ndarray:
    """Rotates the points about the center of their bounding box, in the order x, y, z."""
    center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    rotation = np.eye(3)
    for axis, angle in enumerate(np.deg2rad(degrees)):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        matrix = np.eye(3)
        matrix[i, i] = matrix[j, j] = np.cos(angle)
        matrix[j, i] = np.sin(angle)
        matrix[i, j] = -np.sin(angle)
        rotation = matrix @ rotation
    return (points - center) @ rotation.T + center


def _exists(stage: Usd.Stage, path) -> bool:
    """Whether the prim is defined. A removed prim can remain as an override, e.g. of the session layer."""
    prim = stage.GetPrimAtPath(path)
    return bool(prim) and prim.IsDefined()


def _unique_edges(elements: np.ndarray, local_edges: list[list[int]]) -> np.ndarray:
    """Unique edges (sorted vertex index pairs) of triangles or tets."""
    return np.unique(np.sort(elements[:, local_edges].reshape(-1, 2), axis=1), axis=0)


def _srgb_to_linear(colors: np.ndarray) -> np.ndarray:
    """``displayColor`` is linear: passing the (sRGB) colors of a color map directly would wash them out."""
    return np.where(colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055) ** 2.4)


def _define_preview_surface(
    stage: Usd.Stage, path: str, points: np.ndarray, triangles: np.ndarray, colors, interpolation=None
):
    """Flat shaded mesh of the given triangles (in the current edit target).

    ``colors``: one RGB color, one per triangle, or one per used vertex (``interpolation`` ``vertex``).
    """
    used, indices = np.unique(triangles, return_inverse=True)
    vertices = points[used].astype(np.float32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(triangles)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.reshape(-1).astype(np.int32)))
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([vertices.min(axis=0), vertices.max(axis=0)])))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)  # flat faces, no smoothing
    mesh.CreateDoubleSidedAttr(True)
    if interpolation is None:
        interpolation = UsdGeom.Tokens.constant if len(colors) == 1 else UsdGeom.Tokens.uniform
    primvar = mesh.CreateDisplayColorPrimvar(interpolation)
    primvar.SetInterpolation(interpolation)
    primvar.Set(Vt.Vec3fArray.FromNumpy(np.asarray(colors, dtype=np.float32).reshape(-1, 3)))


def _set_deformation_material(stage: Usd.Stage, path: str, values: np.ndarray | None, per_face: bool, colormap: str):
    """Shows normalized values (per vertex or per face) on a preview mesh with the deformation vis material (in the
    current edit target). ``None`` removes the material again.
    """
    prim = stage.GetPrimAtPath(path)
    binding = UsdShade.MaterialBindingAPI(prim)
    bound = binding.GetDirectBindingRel().GetTargets() if prim.HasAPI(UsdShade.MaterialBindingAPI) else []
    if values is None:
        if bound:
            binding.UnbindAllBindings()
        return
    interpolation = UsdGeom.Tokens.uniform if per_face else UsdGeom.Tokens.vertex
    primvar = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("deformValue", Sdf.ValueTypeNames.FloatArray, interpolation)
    primvar.SetInterpolation(interpolation)
    primvar.Set(Vt.FloatArray.FromNumpy(values.astype(np.float32)))
    material_path = Sdf.Path(f"{DEFORMATION_MATERIAL_PATH}_{colormap}")
    if list(bound) == [material_path]:
        return  # binding again in every frame makes the renderer rebuild the mesh
    if not stage.GetPrimAtPath(material_path):
        create_deform_vis_material(str(material_path), primvar_name="deformValue", colormap=colormap)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(stage.GetPrimAtPath(material_path)))


def _to_world(prim: Usd.Prim, points: np.ndarray) -> np.ndarray:
    # row vector convention; `UsdGeom` instead of `omni.usd`, which only knows the stage of the context
    tf_world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    return points @ tf_world[:3, :3] + tf_world[3, :3]


def compute_prim_tet_mesh_metrics(prim: Usd.Prim) -> TetMeshMetrics:
    """Metrics (in mm, world scale) of the tet mesh stored on a mesh prim w.r.t. its USD triangle mesh."""
    tet_points, tet_indices = _get_tet_data(prim)
    mesh = UsdGeom.Mesh(prim)
    # weld the input mesh (e.g. STL triangle soups), but keep its holes
    points, triangles, _ = clean_tri_mesh(
        np.array(mesh.GetPointsAttr().Get()),
        deformableUtils.triangulate_mesh(mesh),
        TriMeshCleanupCfg(fill_holes=False),
    )
    to_mm = UsdGeom.GetStageMetersPerUnit(prim.GetStage()) * 1000.0
    return compute_tet_mesh_metrics(
        _to_world(prim, tet_points) * to_mm, tet_indices, _to_world(prim, points) * to_mm, triangles
    )


def format_metrics(m: TetMeshMetrics) -> list[tuple[str, str]]:
    """Rows (name, value) of the metrics window. An empty value marks a section header."""

    def yes_no(value):
        return "yes" if value else "NO"

    ratio = m.volume_ratio
    return [
        ("Surface deviation [mm]", ""),
        ("max", f"{m.max_deviation:.4f}"),
        ("max / mean, input -> tet mesh", f"{m.max_deviation_to_tet:.4f} / {m.mean_deviation_to_tet:.4f}"),
        ("max / mean, tet mesh -> input", f"{m.max_deviation_to_input:.4f} / {m.mean_deviation_to_input:.4f}"),
        ("Volume [mm^3]", ""),
        ("tet mesh", f"{m.volume:.4g}"),
        ("input mesh", "n/a (not closed)" if m.input_volume is None else f"{m.input_volume:.4g}"),
        ("tet mesh / input", "n/a" if ratio is None else f"{100 * ratio:.2f} %"),
        ("Counts", ""),
        ("tetrahedra", f"{m.num_tets}"),
        ("tet points", f"{m.num_points}"),
        ("surface triangles", f"{m.num_surface_triangles}"),
        ("input triangles", f"{m.num_input_triangles}"),
        ("input points (welded)", f"{m.num_input_points}"),
        ("Tet quality", ""),
        ("tet volume min [mm^3]", f"{m.min_tet_volume:.3e}"),
        ("tet volume mean / max [mm^3]", f"{m.mean_tet_volume:.3e} / {m.max_tet_volume:.3e}"),
        ("quality min / mean (1 = regular)", f"{m.min_quality:.3f} / {m.mean_quality:.3f}"),
        ("inverted or flat tets", f"{m.num_inverted_tets}"),
        ("tet mesh surface closed", yes_no(m.surface_closed)),
        ("input mesh closed", yes_no(m.input_closed)),
    ]


def _create_tet_data_attributes(prim: Usd.Prim, tet_points, tet_indices, tet_surf_points, tet_surf_indices):
    """Stores the tet mesh data as custom attributes of the mesh prim.

    The attributes can be found in the GUI under "Raw USD Properties" of the prim.
    """

    def vec3(values):
        return Vt.Vec3fArray.FromNumpy(np.asarray(values, dtype=np.float32).reshape(-1, 3))

    def uints(values):
        return Vt.UIntArray(np.asarray(values, dtype=np.int64).reshape(-1).tolist())

    values = (vec3(tet_points), uints(tet_indices), vec3(tet_surf_points), uints(tet_surf_indices))
    for (name, type_name), value in zip(TET_ATTRIBUTES.items(), values):
        prim.CreateAttribute(name, type_name, custom=True).Set(value)


def _create_attachment_data_attributes(prim: Usd.Prim, attachment_offsets, attachment_indices):
    attr_offsets = prim.CreateAttribute("attachment_offsets", Sdf.ValueTypeNames.Vector3fArray)
    attr_offsets.Set(attachment_offsets)

    attr_indices = prim.CreateAttribute("attachment_indices", Sdf.ValueTypeNames.UIntArray)
    attr_indices.Set(attachment_indices)
