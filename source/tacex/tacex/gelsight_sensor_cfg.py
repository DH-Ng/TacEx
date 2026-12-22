import json
from typing import Any, ClassVar, Literal

import cv2
import numpy as np

from isaaclab.sensors import SensorBaseCfg
from isaaclab.utils import configclass

from .gelsight_sensor import GelSightSensor
from .simulation_approaches.gelsight_simulator_cfg import GelSightSimulatorCfg
from .tactile_output import TactileOutput
from .utils.image_augmentation import TactileImageAugmentationCfg
from .utils.marker_detection import detect_markers, fit_marker_appearance
from .utils.markers import MarkerAugmentationCfg, MarkerImageCfg

"""Configuration for a Gelsight tactile sensor."""


@configclass
class GelSightLatencyCfg:
    """Latency of the sensor outputs, e.g. for domain randomization."""

    lag_range: tuple[int, int] = (0, 2)
    """Range (low, high), both inclusive, of the lag in frames. Each env draws its own lag when it is reset.

    A frame is one update of the sensor's buffers. With ``update_period = 0`` this happens whenever the data is read
    after ``update()``, and in every ``update()`` with ``debug_vis`` or ``force_recompute``. Set ``update_period`` to
    the control step to give a frame a fixed duration.
    """

    data_types: list[str] | None = None
    """Outputs (entries of :attr:`GelSightSensorCfg.data_types`) which are delayed. None delays all of them.

    ``indentation_depth`` is never delayed.
    """


@configclass
class GelMarkerCfg:
    """Markers of the gelpad. Only used by marker based simulation approaches and outputs."""

    MarkerImageCfg: ClassVar[type[MarkerImageCfg]] = MarkerImageCfg
    """Type of :attr:`image`, so that ``GelMarkerCfg(image=GelMarkerCfg.MarkerImageCfg(...))`` needs no extra import."""

    MarkerAugmentationCfg: ClassVar[type[MarkerAugmentationCfg]] = MarkerAugmentationCfg
    """Type of :attr:`augmentation`."""

    augmentation: MarkerAugmentationCfg | None = None
    """Randomizes the markers of the gel and the errors of a marker tracker, i.e. the ``marker_motion`` output, per env
    with new values on every reset. None (default): no augmentation. The camera is randomized by
    :attr:`GelSightSensorCfg.tactile_image_augmentation`.

    ``marker_motion_image`` only gets the changes of the layout (shift, rotation, position noise), not the tracking
    errors (jitter, dropout, false detections). Contact motion is still simulated at :attr:`positions`.
    :meth:`GelSightSensor.get_clean_output` returns the output without augmentation.
    """

    positions: str | list[tuple[float, float]] | None = None
    """Positions of the markers without contact (optional).

    One of:

    - the path of an image of the real sensor without contact, cropped like the images of your sensor pipeline. The
      markers are detected in it, set :attr:`grid` to check the result. See also :attr:`fit_image`.
    - the path of a JSON file written by ``scripts/tools/detect_marker_positions.py`` from such an image.
    - a list of (x, y) pixels in an image of size :attr:`positions_img_res` which shows the view of the sensor camera.

    If None, each simulation approach uses its own marker layout (TacSL then has none).

    Used by FOTS and the FEM marker motion simulation (one output marker per position, in this order) and by TacSL's
    ``marker_force`` output.
    """

    positions_img_res: tuple[int, int] = (320, 240)
    """Image size (width, height) of :attr:`positions` given as a list (files have their own)."""

    grid: tuple[int, int] | None = None
    """Expected marker (rows, columns). A different number of positions raises a ``ValueError``."""

    image: MarkerImageCfg = MarkerImageCfg()
    """Appearance of the dots in the ``marker_motion_image`` output."""

    fit_image: bool = True
    """If :attr:`positions` is an image and ``marker_motion_image`` is requested, the sensor fits size, edge blur and
    color of the dots to it (:meth:`fit_appearance`). This overwrites these values of :attr:`image`; set False to keep
    your own. The fit only checks that its values are within limits: compare the simulated with the real image."""

    def fit_appearance(self, image_path: str | None = None) -> dict:
        """Sets size, edge blur and color of :attr:`image` from an image of the real sensor without contact.

        Also sets :attr:`fit_image` to False, so the sensor keeps the result. Check the result by comparing a simulated ``marker_motion_image`` with the real one.

        Args:
            image_path: The image. Default: :attr:`positions`, if that is an image.

        Returns:
            The fitted fields of :attr:`image`.
        """
        path = self.positions if image_path is None else image_path
        image = cv2.imread(path) if isinstance(path, str) else None
        if image is None:
            raise ValueError(f"Cannot read the marker image '{path}'.")
        # with positions given in another way, they belong to the given image only after detection
        positions = self.get_positions((image.shape[1], image.shape[0]))[0] if path == self.positions else None
        values = fit_marker_appearance(image, positions)
        for name, value in values.items():
            setattr(self.image, name, value)
        self.fit_image = False
        return values

    def positions_are_image(self) -> bool:
        """Whether :attr:`positions` is the path of an image."""
        return isinstance(self.positions, str) and not self.positions.lower().endswith(".json")

    def get_positions(self, img_res: tuple[int, int] | None = None) -> tuple[np.ndarray, tuple[int, int]] | None:
        """Marker positions (M, 2) as (x, y) pixels and the image size (width, height) they refer to.

        Args:
            img_res: Scale the positions to this image size. Default: the size they are given in.

        Returns:
            None if :attr:`positions` is not set.
        """
        if self.positions is None:
            return None
        positions, source_res = self.positions, self.positions_img_res
        if isinstance(positions, str):
            if not self.positions_are_image():
                with open(positions) as file:
                    data = json.load(file)
                positions, source_res = data["positions"], data["img_res"]
            else:
                image = cv2.imread(positions)
                if image is None:
                    raise ValueError(f"Cannot read the marker image '{positions}'.")
                positions, source_res = detect_markers(image), (image.shape[1], image.shape[0])
                if len(positions) == 0:
                    raise ValueError(f"No markers found in '{self.positions}'.")
        positions = np.array(positions, dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) == 0:
            raise ValueError("Marker positions must be (x, y) pixel positions.")
        if self.grid is not None and len(positions) != self.grid[0] * self.grid[1]:
            raise ValueError(
                f"Expected {self.grid[0]} x {self.grid[1]} markers, got {len(positions)}. For an image, check the"
                " detection with scripts/tools/detect_marker_positions.py."
            )
        img_res = tuple(source_res if img_res is None else img_res)
        positions = positions * (np.array(img_res, dtype=np.float32) / np.array(source_res, dtype=np.float32))
        return positions, img_res


@configclass
class GelSightSensorCfg(SensorBaseCfg):
    class_type: type = GelSightSensor

    @configclass
    class Dimensions:
        """Dimensions here are in mm (we assume that the world units are meters)"""

        width: float = 0.0
        length: float = 0.0
        height: float = 0.0

        @property
        def as_tuple(self) -> tuple[float, float, float]:
            return self.width, self.length, self.height

    case_dimensions: Dimensions = Dimensions()
    gelpad_dimensions: Dimensions = Dimensions()

    gelpad_underside_to_camera_distance_m: float = 0.024
    """Distance from the sensor camera to the underside of the gelpad, along the viewing direction (in meters).

    Together with ``gelpad_dimensions.height`` this places the undeformed gel surface in front of the camera
    (see :meth:`get_gel_surface_to_camera_distance_m`). The height map is measured relative to that surface.

    Defaults to 0.024 for the GelSight Mini (camera at the bottom of the case, 24 mm below the gelpad).
    """

    # a method, not a property: configclass tries to assign inherited properties in subclasses (e.g. preset cfgs)
    def get_gel_surface_to_camera_distance_m(self) -> float:
        """Distance from the sensor camera to the undeformed gel surface (in meters).

        ``gelpad_underside_to_camera_distance_m + gelpad_dimensions.height``. The sensor camera's far clipping plane
        must be at or behind it. The camera view (``view_width_m`` x ``view_height_m``) is defined at this distance:
        the camera apertures are computed from it, and it is also passed to USD as the camera's focus distance.
        """
        return self.gelpad_underside_to_camera_distance_m + self.gelpad_dimensions.height

    marker_cfg: GelMarkerCfg = GelMarkerCfg()
    """Markers of the gelpad: their positions and how they look."""

    max_indentation_depth: float = 0.0
    """The maximum indentation depth in [m].

    Used e.g. for normalizing height map w.r.t to possible indentation depth range.
    """

    @configclass
    class SensorCameraCfg:
        """Configs for the Camera of the GelSight sensor."""

        prim_name: str = "Camera"
        update_period: float = 0
        resolution: tuple[int, int] = (32, 24)
        data_types: list[str] = ["depth"]
        renderer_cfg: Any = None
        """Renderer of the sensor camera, e.g. ``NewtonWarpRendererCfg()`` to render without Kit/RTX.

        None uses Isaac Lab's default renderer (Isaac RTX, needs Kit).
        """
        raycast_surface: str | None = None
        """Render the depth by ray casting against the Newton model instead of with a camera (no Kit, Newton only).

        "object": the camera sees what presses into a rigid gelpad, rigid shapes and deformables. "soft_gelpad": it sees
        the surface of a deformable gelpad from behind. None: render with a camera, see :attr:`renderer_cfg`.
        Only depth is rendered, see :mod:`tacex.raycast_depth`.
        """
        raycast_ignore_expr: str | None = "/Robot/"
        """Regex of the labels of the bodies, shapes and deformables which are not ray cast, e.g. the gripper around the
        camera. Add a simulated soft gelpad for the surface "object", which would otherwise hide the indenter, e.g.
        ``"/Robot/|/pad_"``. The surface "soft_gelpad" sees all deformables."""

        clipping_range_m: tuple[float, float] = (0.024, 0.028)
        """Near and far clipping plane of the sensor camera (in meters).

        Only limits what is rendered; the gel geometry is defined by
        :attr:`GelSightSensorCfg.gelpad_underside_to_camera_distance_m` and ``gelpad_dimensions``. The far plane must be
        at or behind the gel surface, otherwise the undeformed gel reads as indented.
        """
        update_latest_camera_pose: bool = False

        camera_pos_offset: tuple[float, float, float] = (0.0000, -0.0001, 0.0)
        """Translation of camera w.r.t to sensor frame.

        Even very small changes can lead to relativly big differences in the indentation location.

        Defaults to (0.0000, -0.0001, 0.0) for the GelSight Mini. This offset places the camera in the center of the gelpad frame.
        """

        camera_rot_offset: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        """Quaternion rotation (x, y, z, w) w.r.t. the parent frame. Defaults to (1.0, 0.0, 0.0, 0.0)."""

        mm_per_pixel: float = 0.0634
        """Scale of the real tactile RGB image in mm/pixel, measured on an image with resolution ``reference_img_res``.

        Together with ``reference_img_res`` this defines the physical area the sensor camera sees
        (see ``view_width_m``/``view_height_m``).

        Defaults to 0.0634 - the GelSight Mini value for the 320x240 image after cropping 15% from each border
        (gsrobotics README, measured with a ruler; same value for both axes).

        To measure it yourself, press an object with known dimensions (e.g. a ruler with fine engraved marks or a
        precise grid) onto the gel, capture the image with the same crop/resize as used for the real sensor and divide a
        large known distance (in mm) by its length in pixels. Measure along both axes and near the image center.
        """

        reference_img_res: tuple[int, int] = (320, 240)
        """Resolution (width, height) of the real tactile image for which ``mm_per_pixel`` was measured.

        Independent of the simulated camera ``resolution``: the physical view stays the same,
        whatever resolution is rendered.
        """

        focal_length_cm: float = 1.0
        """Focal length of the sensor camera (in centimeters).

        Does not change what the camera sees: the apertures are computed as
        ``view_size * focal_length / gel_surface_distance`` (see
        :meth:`GelSightSensorCfg.get_gel_surface_to_camera_distance_m`), so the view at the gel surface is always
        ``view_width_m`` x ``view_height_m`` (set via ``mm_per_pixel`` and ``reference_img_res``).

        To compare simulated tactile images of known indenters with real ones, use
        ``scripts/demos/shape_touch/taxim_parameter_playground.py``; ``source/tacex/test/test_sensor_camera.py``
        checks the camera view.
        """

        @property
        def view_width_m(self) -> float:
            """Physical width of the camera view at the undeformed gel surface (in meters).

            Computed as ``reference_img_res[0] * mm_per_pixel``, i.e. the area of the real (already border-cropped)
            tactile image. No border cropping is applied in simulation: the camera renders the cropped view directly.
            """
            return self.reference_img_res[0] * self.mm_per_pixel / 1000.0

        @property
        def view_height_m(self) -> float:
            """Physical height of the camera view at the undeformed gel surface (in meters).

            Computed as ``reference_img_res[1] * mm_per_pixel`` (same scale as the width, i.e. square pixels).
            The simulated camera ``resolution`` should have the same aspect ratio as ``reference_img_res``,
            otherwise the renderer derives the height from the width and the resolution aspect.
            """
            return self.reference_img_res[1] * self.mm_per_pixel / 1000.0

    sensor_camera_cfg: SensorCameraCfg = SensorCameraCfg()

    data_types: list[TactileOutput | str] = [
        TactileOutput.TACTILE_RGB,
        TactileOutput.MARKER_MOTION,
        TactileOutput.HEIGHT_MAP,
        TactileOutput.CAMERA_DEPTH,
        TactileOutput.CAMERA_RGB,
    ]
    """Outputs of the sensor, see :class:`~tacex.TactileOutput` for their shapes and requirements."""

    # freely choose what simulation class should be used, but can also be left None
    optical_sim_cfg: GelSightSimulatorCfg | None = None
    """Cfg class of the optical simulator you want to use."""

    marker_motion_sim_cfg: GelSightSimulatorCfg | None = None
    """Cfg class of the marker motion simulator you want to use."""

    force_field_sim_cfg: GelSightSimulatorCfg | None = None
    """Cfg class of the force field simulator you want to use (e.g. TacSL).

    If it names the same simulation class as another slot, the existing simulator instance is reused.
    """

    TactileImageAugmentationCfg: ClassVar[type[TactileImageAugmentationCfg]] = TactileImageAugmentationCfg
    """Type of :attr:`tactile_image_augmentation`."""

    tactile_image_augmentation: TactileImageAugmentationCfg | None = None
    """Randomizes the camera, i.e. the ``tactile_rgb`` and ``marker_motion_image`` outputs, per env with new values on
    every reset. None (default): no augmentation. The markers of the gel and tracker errors are randomized by
    :attr:`GelMarkerCfg.augmentation`.

    Shift, rotation and scale (e.g. of the camera) also move the positions of ``marker_motion``, on top of
    ``marker_cfg.augmentation``. Shift and rotation cannot be set in both. Other outputs, e.g. ``height_map`` and the
    contact outputs, are not moved.
    :meth:`GelSightSensor.get_clean_output` returns the output without augmentation.
    """

    latency: GelSightLatencyCfg | None = None
    """Delays the outputs by a random number of frames per env. None (default): no latency."""

    contact_sim_cfg: GelSightSimulatorCfg | None = None
    """Cfg class of the contact simulator (``ContactSimulatorCfg``), for the contact outputs."""

    gelpad_prim_path: str | None = None
    """Prim path (regex) of the gelpad, e.g. ``/World/envs/env_.*/Robot/gelsight_mini_gelpad``.

    Used for :attr:`gelpad_visible` and by UIPC-based simulators (e.g. the FEM marker simulation): for them it must match
    the ``prim_path`` of the UIPC object's cfg. The sensor looks that object up in the ``UipcSim`` when it is
    initialized, unless a ``gelpad_obj`` is passed to the sensor.
    """

    gelpad_visible: bool | None = None
    """Shows (True) or hides (False) the gelpad meshes below :attr:`gelpad_prim_path` when the sensor is initialized.

    None (default) leaves them as authored in the asset. Shown pads are also seen by the sensor camera, which then reads
    a full indentation. Can be changed later with :meth:`GelSightSensor.set_gelpad_visibility`.
    """

    compute_indentation_depth_class: Literal["optical_sim", "marker_motion_sim", "default"] = "default"
    """Defines which approach is used for computing the indentation depth.

    You can use the method from your optical simulation (e.g. Taxim), or the one from your marker motion simulation (e.g. if its FEM based).
    By default the minimum value of the height map is used as indentation depth.
    """

    device: str = "cuda"
