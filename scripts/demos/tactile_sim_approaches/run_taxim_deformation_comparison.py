"""Shows Taxim's two gel deformation models next to each other: Gaussian blurs vs. stretched sheet.

Two GelSight Mini sensors are indented by the same object, which moves down and up while drifting sideways. The left
one deforms its gel with Taxim's pyramid of Gaussian blurs (``deform_model="gaussian"``), the right one with the
experimental stretched sheet (``"sheet"``). A window shows, per model, the tactile image and the deformed gel, their
difference and a cross section through the indentation.

The window has controls above the images:

- ``auto press``: presses one object after the other. Untick it to stop and control the press yourself; moving a pose
  slider unticks it too.
- ``object`` (and the previous/next buttons): which shape is pressed. In auto mode its press starts again.
- ``x``, ``y``, ``depth``, ``rotation``: pose of the object in manual mode.
- ``sheet length``, ``sheet bending``, ``contact scale``: deformation parameters, changed live.

The objects are posed directly (no robot, no physics), the scene only renders.

Usage:
    python run_taxim_deformation_comparison.py
    # headless: save a video and one image per shape
    python run_taxim_deformation_comparison.py --headless --output_dir outputs/demos/taxim_deformation
"""

from __future__ import annotations

import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Compare Taxim's gaussian and sheet gel deformation side by side.")
parser.add_argument(
    "--shapes",
    type=str,
    nargs="+",
    default=None,
    help=(
        "Names (prefixes) of the shapes in tacex_assets/data/Props/tactile_test_shapes. Default: all of them, starting"
        " with a selection; headless only the selection."
    ),
)
parser.add_argument("--depth_mm", type=float, default=1.0, help="largest indentation depth")
parser.add_argument("--contact_scale", type=float, default=0.4, help="gaussian: Taxim's contact_scale")
parser.add_argument("--sheet_length_mm", type=float, default=0.6, help="sheet: decay length around contacts")
parser.add_argument("--sheet_bending_mm", type=float, default=0.0, help="sheet: bending stiffness")
parser.add_argument("--frames_per_shape", type=int, default=90, help="frames of one press")
parser.add_argument(
    "--num_frames", type=int, default=None, help="stop after this many frames (headless default: one press per shape)"
)
parser.add_argument("--output_dir", type=str, default=None, help="save video and images (headless default: outputs/)")
parser.add_argument(
    "--randomize",
    action="store_true",
    help="Random position, rotation and depth for every automatic press (the same for both models).",
)
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

"""Rest everything follows."""

import numpy as np
import torch
import traceback
from dataclasses import dataclass
from pathlib import Path

import cv2
from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg
from isaaclab_physx.renderers.isaac_rtx_renderer_utils import apply_isaac_rtx_global_settings
from pxr import Gf, Sdf, UsdGeom, Vt

import isaaclab.sim as sim_utils

from tacex import GelSightSensor

from tacex_assets import TACEX_ASSETS_DATA_DIR
from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG

SHAPES_DIR = Path(TACEX_ASSETS_DATA_DIR) / "Props" / "tactile_test_shapes"
MODELS = ["gaussian", "sheet"]
SPACING_M = 0.05
"""Distance between the two sensors."""
PARK_Z = -1.0
"""Hidden shapes wait here, behind the cameras."""
PLOT_HEIGHT = 240
GEL_PIXELS_PER_MM = 16.25
"""Resolution of the gel height map; its columns run along the sensor's x axis, its rows along y."""
GEL_MESH_STRIDE = 2
"""Only every n-th pixel of the height map is a vertex of the deforming plane."""
GEL_MESH_MARGIN_MM = 0.03
"""The deformed plane is pushed this far out of the gel where it touches, so that the indenter does not poke through."""
VIEWPORT_PARTITION = "viewport_only"
"""RTX scene partition of the visualization planes: the viewport camera is in it, the sensor cameras are not."""
DEFAULT_SHAPES = ["obj_11_sphere", "obj_07_cross_lines", "obj_09_dots", "obj_18_wave1", "obj_02_hexagon"]


class ComparisonScene:
    """One sensor per deformation model, each with its own copies of the shapes."""

    def __init__(self, shapes: list[str], device: str):
        self.device = device
        self.sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=0.01,
                device=device,
            )
        )
        # for the translucent planes
        apply_isaac_rtx_global_settings(IsaacRtxRendererGlobalSettingsCfg(enable_translucency=True))
        self.stage = sim_utils.get_current_stage()
        self.sim.set_camera_view((0.0, -0.12, 0.08), (0.0, 0.0, 0.025))
        light = sim_utils.DomeLightCfg(intensity=2000.0)
        light.func("/World/light", light)

        self.origins = [np.array([(i - 0.5) * SPACING_M, 0.0, 0.0]) for i in range(len(MODELS))]
        for model, origin in zip(MODELS, self.origins):
            sim_utils.create_prim(f"/World/{model}", "Xform", translation=tuple(origin))
            sim_utils.create_prim(f"/World/{model}/Sensor", "Xform")
            for name in shapes:
                path = f"/World/{model}/{name}"
                sim_utils.create_prim(path, "Xform", translation=(0.0, 0.0, PARK_Z))
                spawn = sim_utils.UsdFileCfg(
                    usd_path=str(SHAPES_DIR / f"{name}.usd"),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=False),
                    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                )
                spawn.func(f"{path}/geometry", spawn)

        self.sensors = []
        for model in MODELS:
            cfg = GELSIGHT_MINI_TAXIM_CFG.replace(
                prim_path=f"/World/{model}/Sensor",
                update_period=0.0,
                data_types=["height_map", "tactile_rgb"],
                device=device,
                debug_vis=False,
            )
            cfg.optical_sim_cfg = cfg.optical_sim_cfg.replace(
                device=device,
                taxim_parameters={
                    "simulator": {
                        "deform_model": model,
                        "contact_scale": args_cli.contact_scale,
                        "sheet_length_mm": args_cli.sheet_length_mm,
                        "sheet_bending_mm": args_cli.sheet_bending_mm,
                    }
                },
            )
            self.sensors.append(GelSightSensor(cfg))
        self.sim.reset()

        self.shapes = shapes
        cfg = self.sensors[0].cfg
        self.gel_distance_mm = cfg.get_gel_surface_to_camera_distance_m() * 1000.0
        self.camera_offset_m = np.array(cfg.sensor_camera_cfg.camera_pos_offset)
        self._add_depth_planes()
        if not args_cli.headless:
            self._add_labels()
        for _ in range(5):  # warm up the renderer
            self.step(shapes[0], np.array([0.0, 0.0]), -1.0)

    def _add_depth_planes(self):
        """Thin translucent planes at the undeformed gel surface (blue) and at the current press depth (red).

        The shapes' tips are at the gel surface when pressed 0 mm, so the distance between the planes shows how deep
        they go; the red one follows the shape in :meth:`step`. Visual only.
        """
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        thickness = 0.0002
        surface_z = self.gel_distance_mm / 1000.0 + self.camera_offset_m[2]
        planes = [("gel_surface", 0.0, (0.2, 0.5, 1.0), 0.5), ("max_depth", args_cli.depth_mm, (1.0, 0.2, 0.2), 0.3)]
        self.gel_meshes = []
        for model in MODELS:
            if not args_cli.headless:
                # the blue plane deforms like the gel; see update_gel_meshes
                self.gel_meshes.append(self._create_gel_mesh(stage, model, surface_z))
            for name, depth_mm, color, opacity in planes:
                if name == "gel_surface" and not args_cli.headless:
                    continue
                # sensing area of the GelSight Mini, centered below the camera; the top face is at the plane's height
                z = surface_z - depth_mm / 1000.0 - thickness / 2
                # local to /World/{model}, which is already translated to the sensor's origin
                position = np.array([self.camera_offset_m[0], self.camera_offset_m[1], z])
                cfg = sim_utils.CuboidCfg(
                    size=(0.0188, 0.0141, thickness),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, opacity=opacity),
                )
                cfg.func(f"/World/{model}/{name}", cfg, translation=tuple(position))
                self._hide_from_sensors(stage.GetPrimAtPath(f"/World/{model}/{name}"))
        viewport_camera = stage.GetPrimAtPath("/OmniverseKit_Persp")
        if viewport_camera:
            viewport_camera.CreateAttribute("omni:scenePartition", Sdf.ValueTypeNames.Token).Set(VIEWPORT_PARTITION)
        self._surface_z = surface_z
        self._plane_thickness = thickness
        self._visible_shape = None

    @staticmethod
    def _hide_from_sensors(prim):
        """Keeps a visualization prim out of the sensor camera images."""
        primvars = UsdGeom.PrimvarsAPI(prim)
        primvars.CreatePrimvar("omni:scenePartition", Sdf.ValueTypeNames.Token).Set(VIEWPORT_PARTITION)
        primvars.CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)

    def _add_labels(self):
        """Labels left of the gels in the viewport, which tell which deformation model each sensor uses."""
        from omni import ui
        from omni.kit.viewport.utility import get_active_viewport_window
        from omni.ui import scene as sc

        window = get_active_viewport_window()
        if window is None:
            return
        surface_z = self.gel_distance_mm / 1000.0 + self.camera_offset_m[2]
        with window.get_frame("taxim_deformation_labels"):
            self._label_view = sc.SceneView()
            with self._label_view.scene:
                for model, origin in zip(MODELS, self.origins):
                    x, y, z = origin + np.array(
                        [self.camera_offset_m[0] - 0.0188 / 2 - 0.002, self.camera_offset_m[1], surface_z]
                    )
                    with sc.Transform(transform=sc.Matrix44.get_translation_matrix(x, y, z)):
                        sc.Label(model, alignment=ui.Alignment.RIGHT_CENTER, color=ui.color(0.1), size=20)
            window.viewport_api.add_scene_view(self._label_view)

    def _create_gel_mesh(self, stage, model: str, surface_z: float) -> UsdGeom.Mesh:
        """Translucent grid, flat at the gel surface until :meth:`update_gel_meshes` deforms it."""
        rows, cols = 240 // GEL_MESH_STRIDE, 320 // GEL_MESH_STRIDE
        path = f"/World/{model}/gel_surface"
        mesh = UsdGeom.Mesh.Define(stage, path)
        index = np.arange(rows * cols).reshape(rows, cols)
        quads = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], axis=-1).reshape(-1, 4)
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(quads), 4, dtype=np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(quads.reshape(-1).astype(np.int32)))
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.AddTranslateOp().Set(Gf.Vec3d(self.camera_offset_m[0], self.camera_offset_m[1], surface_z))
        material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.5, 1.0), opacity=0.5)
        material.func(f"/World/Looks/gel_{model}", material)
        sim_utils.bind_visual_material(path, f"/World/Looks/gel_{model}")
        self._hide_from_sensors(mesh.GetPrim())
        # vertex positions in m: x along the columns, y along the rows of the height map
        pixel_m = GEL_MESH_STRIDE / GEL_PIXELS_PER_MM / 1000.0
        grid_y, grid_x = np.mgrid[0:rows, 0:cols]
        self._grid_xy = np.stack(
            [(grid_x - (cols - 1) / 2) * pixel_m, (grid_y - (rows - 1) / 2) * pixel_m], axis=-1
        ).reshape(-1, 2)
        self.update_gel_mesh(mesh, np.zeros((240, 320)))
        return mesh

    def update_gel_mesh(self, mesh: UsdGeom.Mesh, gel_mm: np.ndarray):
        heights = np.minimum(gel_mm[::GEL_MESH_STRIDE, ::GEL_MESH_STRIDE], 0.0).reshape(-1)
        # the margin fades in over the first 0.05 mm of deformation, so the flat gel stays flat
        heights = (heights - GEL_MESH_MARGIN_MM * np.clip(-heights / 0.05, 0.0, 1.0)) / 1000.0
        points = np.concatenate([self._grid_xy, heights[:, None]], axis=1).astype(np.float32)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))

    def _show_only(self, shape: str):
        """Hides all other shapes; moving them away is not always picked up by the viewport."""
        if shape == self._visible_shape:
            return
        for model in MODELS:
            for name in self.shapes:
                imageable = UsdGeom.Imageable(self.stage.GetPrimAtPath(f"/World/{model}/{name}"))
                imageable.MakeVisible() if name == shape else imageable.MakeInvisible()
        self._visible_shape = shape

    def set_parameters(self, **parameters: float):
        """Changes Taxim parameters (e.g. ``sheet_length_mm``) of both sensors; used from the next step on."""
        for sensor in self.sensors:
            for name, value in parameters.items():
                setattr(sensor.optical_simulator._taxim.sim_params, name, value)

    def step(
        self, shape: str, offset_mm: np.ndarray, depth_mm: float, yaw_deg: float = 0.0
    ) -> list[dict[str, np.ndarray]]:
        """Presses the shape ``depth_mm`` into both gels (negative: above them) and renders.

        Returns per model the ``object`` height map, deformed ``gel`` (both mm) and the ``image`` (BGR).
        """
        self._show_only(shape)
        # positions are relative to /World/{model}, i.e. to the sensor
        plane_z = self._surface_z - max(depth_mm, 0.0) / 1000.0 - self._plane_thickness / 2
        # the shapes point to +z with their origin at the tip: rotate by 180 deg about x, then yaw about z
        half = np.deg2rad(yaw_deg) / 2.0
        # camera frame (x, y, distance) -> sensor frame, which is axis aligned with it
        camera_mm = np.array([offset_mm[0], offset_mm[1], self.gel_distance_mm - depth_mm])
        for model in MODELS:
            plane_position = np.array([self.camera_offset_m[0], self.camera_offset_m[1], plane_z])
            self._set_pose(f"/World/{model}/max_depth", plane_position, (0.0, 0.0, 0.0, 1.0))
            for name in self.shapes:
                if name == shape:
                    position = camera_mm / 1000.0 + self.camera_offset_m
                else:
                    position = np.array([0.0, 0.0, PARK_Z])
                self._set_pose(f"/World/{model}/{name}", position, (np.cos(half), np.sin(half), 0.0, 0.0))
        for _ in range(2):
            self.sim.render()

        results = []
        for sensor in self.sensors:
            sensor.update(self.sim.get_physics_dt(), force_recompute=True)
            height = sensor.data.output["height_map"]
            taxim = sensor.optical_simulator._taxim
            with torch.no_grad():
                # Taxim has no public accessor for the deformed gel
                gel = taxim._TaximTorch__compute_gel_pad_deformation(height.to(taxim.device))[0]
            rgb = (sensor.data.output["tactile_rgb"][0].clamp(0, 1) * 255).byte().cpu().numpy()
            results.append({"object": height[0].cpu().numpy(), "gel": gel[0].cpu().numpy(), "image": rgb[..., ::-1]})
        for mesh, result in zip(self.gel_meshes, results):
            self.update_gel_mesh(mesh, result["gel"])
        if self.gel_meshes:
            # the mesh follows the height maps, which come from the renders above: show it with the shapes' new poses
            self.sim.render()
        return results

    def _set_pose(self, path: str, position: np.ndarray, orientation: tuple[float, float, float, float]):
        """Sets the pose of a prim in the frame of its parent. ``orientation`` is (x, y, z, w)."""
        prim = self.stage.GetPrimAtPath(path)
        prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, position)))
        x, y, z, w = map(float, orientation)
        orient = prim.GetAttribute("xformOp:orient")
        orient.Set(type(orient.Get())(w, x, y, z))

    def close(self):
        self.sim.stop()
        self.sim.clear_instance()


def put_text(image: np.ndarray, text: str):
    cv2.putText(image, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def cross_section(width: int, results: list[dict], depth_range_mm: float) -> np.ndarray:
    """Object and both deformed gels along the image row or column with the most structure of the object."""
    inside = np.minimum(results[0]["object"], 0.0)
    # total variation: a line crossing many edges and slopes shows the most
    variation = [np.abs(np.diff(inside, axis=axis)).sum(axis=axis) for axis in (1, 0)]
    along_row = variation[0].max() >= variation[1].max()
    index = int(np.argmax(variation[0 if along_row else 1]))

    def profile(height):
        return height[index] if along_row else height[:, index]

    plot = np.full((PLOT_HEIGHT, width, 3), 255, np.uint8)
    top, bottom = 0.3, -depth_range_mm - 0.1
    columns = np.linspace(0, width - 1, len(profile(inside)))

    def y(height_mm):
        return (top - height_mm) / (top - bottom) * (PLOT_HEIGHT - 1)

    for level in np.arange(0.0, bottom, -0.25):
        cv2.line(plot, (0, int(y(level))), (width - 1, int(y(level))), (220, 220, 220), 1)
        cv2.putText(plot, f"{level:.2f} mm", (4, int(y(level)) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120,) * 3, 1)
    curves = [
        ("object", results[0]["object"], (0, 0, 0)),
        ("gaussian", results[0]["gel"], (200, 90, 0)),
        ("sheet", results[1]["gel"], (0, 110, 230)),
    ]
    for i, (name, height, color) in enumerate(curves):
        values = profile(height)
        points = np.stack([columns, y(values)], axis=1).round().astype(np.int32)
        # leave out the parts above the plot (the object far from the gel)
        for a, b, va, vb in zip(points[:-1], points[1:], values[:-1], values[1:]):
            if va < top and vb < top:
                cv2.line(plot, tuple(a), tuple(b), color, 2 if name != "object" else 1, cv2.LINE_AA)
        cv2.putText(plot, name, (width - 90, PLOT_HEIGHT - 50 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    put_text(plot, f"cross section along image {'row' if along_row else 'column'} {index}")
    return plot


def compose(results: list[dict], caption: str, depth_range_mm: float) -> np.ndarray:
    """Window content: images and gels of both models, their differences and a cross section."""
    gaussian, sheet = results

    def colored(height):
        scaled = np.clip((height + depth_range_mm) / (depth_range_mm + 0.05), 0, 1)
        return cv2.applyColorMap((255 * scaled).astype(np.uint8), cv2.COLORMAP_VIRIDIS)

    difference_image = np.clip(
        127 + 4 * (sheet["image"].astype(np.int16) - gaussian["image"].astype(np.int16)), 0, 255
    ).astype(np.uint8)
    difference = sheet["gel"] - gaussian["gel"]
    difference_gel = cv2.applyColorMap(
        np.clip(127.5 + 127.5 * difference / 0.3, 0, 255).astype(np.uint8), cv2.COLORMAP_TWILIGHT_SHIFTED
    )
    rows = [
        [
            (gaussian["image"], "gaussian: image"),
            (sheet["image"], "sheet: image"),
            (difference_image, "difference x4"),
        ],
        [
            (colored(gaussian["gel"]), "gaussian: gel height"),
            (colored(sheet["gel"]), "sheet: gel height"),
            (difference_gel, f"sheet - gaussian (max {np.abs(difference).max():.2f} mm)"),
        ],
    ]
    panels = []
    for row in rows:
        tiles = []
        for image, label in row:
            tile = image.copy()
            put_text(tile, label)
            tiles.append(tile)
        panels.append(np.hstack(tiles))
    grid = np.vstack(panels)
    plot = cross_section(grid.shape[1], results, depth_range_mm)
    footer = np.zeros((28, grid.shape[1], 3), np.uint8)
    put_text(footer, caption)
    return np.vstack([grid, plot, footer])


@dataclass
class Controls:
    """What is pressed how, and the deformation parameters; changed by the animation or the user."""

    shapes: list[str]
    frames_per_press: int
    press_depth_mm: float
    """Largest depth of the automatic presses."""
    sheet_length_mm: float
    sheet_bending_mm: float
    contact_scale: float
    auto: bool = True
    shape_index: int = 0
    phase: int = 0
    """Frame within the automatic press."""
    x_mm: float = 0.0
    y_mm: float = 0.0
    depth_mm: float = 0.0
    yaw_deg: float = 0.0
    randomize: bool = False
    """Draws a new offset, rotation and depth for every automatic press."""
    _press: tuple[float, float, float, float] | None = None
    """(x_mm, y_mm, yaw_deg, depth scale) of the current press."""

    @property
    def shape(self) -> str:
        return self.shapes[self.shape_index]

    def select(self, index: int):
        """Shows another shape; its automatic press starts from the beginning."""
        self.shape_index = index % len(self.shapes)
        self.phase = 0
        self._press = None

    def animate(self):
        """Pose of the current frame of the automatic press: down and up again while drifting sideways."""
        progress = self.phase / self.frames_per_press
        self.depth_mm = -0.1 + (self.press_depth_mm + 0.1) * float(np.sin(np.pi * progress))
        self.x_mm = 2.0 * float(np.sin(2 * np.pi * progress))
        self.y_mm = 1.0 * float(np.sin(np.pi * progress))
        self.yaw_deg = 0.0
        if self.randomize:
            if self._press is None:
                self._press = tuple(np.random.uniform([-3.0, -2.0, -180.0, 0.5], [3.0, 2.0, 180.0, 1.0]).tolist())
            x_mm, y_mm, self.yaw_deg, depth_scale = self._press
            self.x_mm += x_mm
            self.y_mm += y_mm
            self.depth_mm = -0.1 + (self.depth_mm + 0.1) * depth_scale

    def advance(self):
        """Next frame of the automatic press, then the next shape."""
        self.phase += 1
        if self.phase >= self.frames_per_press:
            self.select(self.shape_index + 1)


class Window:
    """Isaac Sim window with the controls and the comparison image."""

    POSE_SLIDERS = [
        ("x_mm", "x (mm)", -8.0, 8.0),
        ("y_mm", "y (mm)", -6.0, 6.0),
        ("depth_mm", "depth (mm)", -0.2, 2.0),
        ("yaw_deg", "rotation (deg)", -180.0, 180.0),
    ]
    PARAMETER_SLIDERS = [
        ("sheet_length_mm", "sheet length (mm)", 0.05, 4.0),
        ("sheet_bending_mm", "sheet bending (mm)", 0.0, 1.0),
        ("contact_scale", "gaussian contact scale", 0.0, 1.0),
    ]
    CONTROLS_HEIGHT = 270

    def __init__(self, controls: Controls, width: int, height: int):
        from omni import ui

        self.controls = controls
        self.size = (width, height)
        # True while the widgets are updated from the controls: their callbacks are not user input then
        self._syncing = False
        self.provider = ui.ByteImageProvider()
        self.window = ui.Window(
            "Taxim: gaussian vs. sheet", width=width + 20, height=height + self.CONTROLS_HEIGHT + 30
        )
        self.sliders = {}
        with self.window.frame, ui.ScrollingFrame(), ui.VStack(spacing=4, height=0):
            with ui.HStack(height=24, spacing=6):
                ui.Label("auto press", width=160)
                self.auto = ui.CheckBox(width=24)
                self.auto.model.set_value(controls.auto)
                self.auto.model.add_value_changed_fn(lambda model: self._set_auto(model.as_bool))
                ui.Button("restart press", width=120, clicked_fn=self._restart)
            with ui.HStack(height=24, spacing=6):
                ui.Label("object", width=160)
                ui.Button("< previous", width=100, clicked_fn=lambda: self._select(controls.shape_index - 1))
                self.combo = ui.ComboBox(controls.shape_index, *controls.shapes)
                self.combo.model.add_item_changed_fn(
                    lambda model, item: self._select(model.get_item_value_model().as_int)
                )
                ui.Button("next >", width=100, clicked_fn=lambda: self._select(controls.shape_index + 1))
            for name, label, low, high in self.POSE_SLIDERS + self.PARAMETER_SLIDERS:
                with ui.HStack(height=22, spacing=6):
                    ui.Label(label, width=160)
                    slider = ui.FloatSlider(min=low, max=high)
                    slider.model.set_value(getattr(controls, name))
                    slider.model.add_value_changed_fn(lambda model, name=name: self._set_value(name, model.as_float))
                    self.sliders[name] = slider
            ui.ImageWithProvider(self.provider, width=width, height=height)

    def _set_auto(self, auto: bool):
        if not self._syncing and auto != self.controls.auto:
            self.controls.auto = auto

    def _set_value(self, name: str, value: float):
        # omni.ui may report values without user input (e.g. when the widget is first drawn): ignore unchanged ones
        if self._syncing or abs(value - getattr(self.controls, name)) < 1e-6:
            return
        setattr(self.controls, name, value)
        if name in (slider[0] for slider in self.POSE_SLIDERS) and self.controls.auto:
            print(f"[INFO]: auto press stopped by slider '{name}' (value {value:.3f})", flush=True)
            self.controls.auto = False

    def _select(self, index: int):
        if not self._syncing and index != self.controls.shape_index:
            self.controls.select(index)

    def _restart(self):
        self.controls.phase = 0
        self.controls.auto = True

    def show(self, image: np.ndarray):
        """Shows the image and updates the widgets which the animation or buttons changed."""
        rgba = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
        self.provider.set_bytes_data(rgba.flatten().data, list(self.size))
        self._syncing = True
        try:
            if self.auto.model.as_bool != self.controls.auto:
                self.auto.model.set_value(self.controls.auto)
            selected = self.combo.model.get_item_value_model()
            if selected.as_int != self.controls.shape_index:
                selected.set_value(self.controls.shape_index)
            for name, slider in self.sliders.items():
                if abs(slider.model.as_float - getattr(self.controls, name)) > 1e-6:
                    slider.model.set_value(getattr(self.controls, name))
        finally:
            self._syncing = False


def main():
    available = sorted(p.stem for p in SHAPES_DIR.glob("*.usd"))
    headless = args_cli.headless
    patterns = args_cli.shapes
    if patterns is None:
        patterns = DEFAULT_SHAPES if headless else DEFAULT_SHAPES + available
    shapes = []
    for pattern in patterns:
        matches = [name for name in available if name.startswith(pattern)]
        if not matches:
            raise ValueError(f"Unknown shape '{pattern}'. Available: {available}")
        shapes += [name for name in matches if name not in shapes]

    scene = ComparisonScene(shapes, args_cli.device)
    controls = Controls(
        shapes,
        args_cli.frames_per_shape,
        args_cli.depth_mm,
        args_cli.sheet_length_mm,
        args_cli.sheet_bending_mm,
        args_cli.contact_scale,
        randomize=args_cli.randomize,
    )
    output_dir = args_cli.output_dir or ("outputs/demos/taxim_deformation" if headless else None)
    num_frames = args_cli.num_frames
    if num_frames is None and headless:
        num_frames = len(shapes) * args_cli.frames_per_shape
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    window, video = None, None
    print("[INFO]: Setup complete...", flush=True)

    frame = 0
    while simulation_app.is_running() and (num_frames is None or frame < num_frames):
        if controls.auto:
            controls.animate()
        scene.set_parameters(
            sheet_length_mm=controls.sheet_length_mm,
            sheet_bending_mm=controls.sheet_bending_mm,
            contact_scale=controls.contact_scale,
        )
        offset = np.array([controls.x_mm, controls.y_mm])
        results = scene.step(controls.shape, offset, controls.depth_mm, controls.yaw_deg)
        caption = (
            f"{controls.shape}   depth {max(controls.depth_mm, 0.0):.2f} mm   sheet length"
            f" {controls.sheet_length_mm:.2f} mm, bending {controls.sheet_bending_mm:.2f} mm   contact scale"
            f" {controls.contact_scale:.2f}"
        )
        view = compose(results, caption, max(args_cli.depth_mm, controls.depth_mm))
        if not headless:
            window = window or Window(controls, view.shape[1], view.shape[0])
            window.show(view)
        if output_dir:
            if video is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video = cv2.VideoWriter(str(output_dir / "comparison.mp4"), fourcc, 30, view.shape[1::-1])
            video.write(view)
            if controls.auto and controls.phase == controls.frames_per_press // 2:
                cv2.imwrite(str(output_dir / f"{controls.shape}.png"), view)
        if controls.auto:
            controls.advance()
        frame += 1

    if video is not None:
        video.release()
        print(f"[INFO]: DONE: {frame} frames saved to {output_dir.resolve()}", flush=True)
    scene.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(traceback.format_exc(), flush=True)
        raise
    finally:
        # an error leaves the simulation open
        sim = sim_utils.SimulationContext.instance()
        if sim is not None:
            sim.stop()
            sim.clear_instance()
        simulation.close()
