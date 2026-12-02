import json
import numpy as np
from typing import Literal

from isaaclab.sensors import SensorBaseCfg
from isaaclab.utils import configclass

from .gelsight_sensor import GelSightSensor
from .simulation_approaches.gelsight_simulator_cfg import GelSightSimulatorCfg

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

    marker_positions: str | list[tuple[float, float]] | None = None
    """Positions of the gelpad markers without contact, for marker based simulation approaches (optional).

    Either the path of a JSON file written by ``scripts/tools/detect_marker_positions.py`` from an image of the real
    sensor, or a list of (x, y) pixels in an image of size :attr:`marker_positions_img_res` which shows the view of the
    sensor camera. If None, each simulation approach uses its own marker layout (TacSL then has none).

    Used by FOTS and the FEM marker motion simulation (one output marker per position, in this order) and by TacSL's
    ``marker_force`` output.
    """

    marker_positions_img_res: tuple[int, int] = (320, 240)
    """Image size (width, height) of :attr:`marker_positions` given as a list (a JSON file stores its own)."""

    def get_marker_positions(self, img_res: tuple[int, int] | None = None) -> tuple[np.ndarray, tuple[int, int]] | None:
        """Marker positions (M, 2) as (x, y) pixels and the image size (width, height) they refer to.

        Args:
            img_res: Scale the positions to this image size. Default: the size they are given in.

        Returns:
            None if :attr:`marker_positions` is not set.
        """
        if self.marker_positions is None:
            return None
        positions, source_res = self.marker_positions, self.marker_positions_img_res
        if isinstance(positions, str):
            with open(positions) as file:
                data = json.load(file)
            positions, source_res = data["positions"], data["img_res"]
        positions = np.array(positions, dtype=np.float32)
        if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) == 0:
            raise ValueError("marker_positions must contain (x, y) pixel positions.")
        img_res = tuple(source_res if img_res is None else img_res)
        positions = positions * (np.array(img_res, dtype=np.float32) / np.array(source_res, dtype=np.float32))
        return positions, img_res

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

        camera_rot_offset: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)
        """Quaternion rotation (w, x, y, z) w.r.t. the parent frame. Defaults to (0.0, 1.0, 0.0, 0.0)."""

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

    data_types: list[str] = [
        "tactile_rgb",
        "marker_motion",
        "height_map",
        "camera_depth",
        "camera_rgb",
    ]
    """Output of the GelSight Sensor

    - height_map: Generated by the sensor camera. Shape = the camera resolution specified in the SensorCameraCfg.
    - tactile_rgb: Tactile RGB image. Shape = tactile_img_resolution specified in the OpticalSimulator class.
    - marker_motion: Initial and current positions of the gelpad markers.
        Shape (num_envs, 2, num_markers_markers, 2)
        - dim = 1: initial, current markers
        - dim = 2: marker pos (x,y) in the image (x = width, y = height)
    - contact_depth: depth of the contacts in mm, 0 elsewhere (requires ``contact_sim_cfg``).
        Shape (num_envs, height, width) of the camera resolution, with ``surface_model_path`` of the tactile image
        resolution.
    - contact_mask: 1 where in contact, 0 elsewhere (requires ``contact_sim_cfg``). Shape as ``contact_depth``.
    - camera_depth: depth image from the sensor camera
    - camera_rgb: rgb image from the sensor camera
    - force_field: per-point contact forces on the gelpad surface (requires ``force_field_sim_cfg``).
        Dict of tensors, keys and shapes defined by the force field simulator (e.g. TacSL:
        ``points_pos_w`` (num_envs, P, 3), ``penetration_depth`` (num_envs, P), ``normal_force`` (num_envs, P),
        ``shear_force`` (num_envs, P, 2)).
    - marker_force: forces per gelpad marker (requires ``force_field_sim_cfg`` with marker positions). Shape
        (num_envs, num_markers, 3): shear x (right) and y (down) in the camera image, normal in [0, 1].
    - force_field_image: RGB image of the force field in [0, 1] (requires ``force_field_sim_cfg``, works with or
        without ``force_field``). Shape (num_envs, height, width, 3), layout defined by the force field simulator.
    """

    optical_sim_cfg: GelSightSimulatorCfg | None = (
        None  # freely choose what simulation class, but can also be left None
    )
    """Cfg class of the optical simulator you want to use."""

    marker_motion_sim_cfg: GelSightSimulatorCfg | None = None
    """Cfg class of the marker motion simulator you want to use."""

    force_field_sim_cfg: GelSightSimulatorCfg | None = None
    """Cfg class of the force field simulator you want to use (e.g. TacSL).

    If it names the same simulation class as another slot, the existing simulator instance is reused.
    """

    latency: GelSightLatencyCfg | None = None
    """Delays the outputs by a random number of frames per env. None (default): no latency."""

    contact_sim_cfg: GelSightSimulatorCfg | None = None
    """Cfg class of the contact simulator (``ContactSimulatorCfg``), for the contact outputs."""

    gelpad_prim_path: str | None = None
    """Prim path (regex) of the UIPC object that simulates the gelpad, e.g. ``/World/envs/env_.*/Robot/gelsight_mini_gelpad``.

    Must match the ``prim_path`` of the object's cfg. The sensor looks the object up in the ``UipcSim`` when it is
    initialized. Only needed for UIPC-based simulators (e.g. the FEM marker simulation) and ignored if a
    ``gelpad_obj`` is passed to the sensor.
    """

    compute_indentation_depth_class: Literal["optical_sim", "marker_motion_sim", "default"] = "default"
    """Defines which approach is used for computing the indentation depth.

    You can use the method from your optical simulation (e.g. Taxim), or the one from your marker motion simulation (e.g. if its FEM based).
    By default the minimum value of the height map is used as indentation depth.
    """

    device: str = "cuda"
