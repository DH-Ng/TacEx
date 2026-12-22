from __future__ import annotations

import logging
import re
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import warp as wp
from pxr import Sdf, Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg, SensorBase
from isaaclab.sim.views import FrameView

from .gelsight_sensor_data import GelSightSensorData
from .latency import FrameDelayBuffer
from .raycast_depth import RaycastCamera
from .simulation_approaches.gelsight_simulator import GelSightSimulator
from .tactile_output import SIMULATED_OUTPUTS, SimulatorSlot, TactileOutput
from .utils.debug_vis import SensorDebugWindow, to_rgba
from .utils.image_augmentation import TactileImageAugmentation
from .utils.markers import MarkerAugmentation, render_marker_image
from .utils.tactile_viewer_panel import TactileViewerPanel

# from torchvision.transforms import v2


# from isaaclab.sensors.sensor_base_cfg import SensorBaseCfg
# from isaaclab.sensors.camera.camera import Camera
# from isaaclab.sensors.camera.camera_cfg import CameraCfg

if TYPE_CHECKING:
    from .gelsight_sensor_cfg import GelSightSensorCfg
    from .simulation_approaches.gelsight_simulator_cfg import GelSightSimulatorCfg

logger = logging.getLogger(__name__)


class _Flag:
    """In-memory stand-in for a ``Usd.Attribute``."""

    def __init__(self):
        self.value = None

    def Get(self):
        return self.value

    def Set(self, value):
        self.value = value


class _PrimStandIn:
    """Holds the ``debug_<data_type>`` flags of the sensor of an env which has no prim on the stage."""

    def __init__(self):
        self._attributes: dict[str, _Flag] = {}

    def CreateAttribute(self, name: str, type_name) -> _Flag:
        return self._attributes.setdefault(name, _Flag())

    def GetAttribute(self, name: str) -> _Flag | None:
        return self._attributes.get(name)


class _PrimPathView:
    """Minimal stand-in for :class:`FrameView` (``count``, ``prims``, ``prim_paths``) without any pose access.

    Newton refuses a ``FrameView`` on prims that are physics bodies, which the sensor prim of a rigid gripper is.
    """

    def __init__(self, prim_path_expr: str, stage, num_envs: int):
        # Newton clones the envs internally: the stage may only hold the prims of the source env. ``prims`` still has one
        # entry per env (in env order), so that the debug outputs of every env can be selected.
        found = sim_utils.find_matching_prims(prim_path_expr, stage=stage)
        self.prim_paths = [prim.GetPath().pathString for prim in found]
        self.prims = [_PrimStandIn() for _ in range(num_envs)]
        for prim, path in zip(found, self.prim_paths, strict=True):
            env = re.search(r"/env_(\d+)/", path)
            self.prims[int(env.group(1)) if env else 0] = prim
        self.count = num_envs
        self._prim_path_expr = prim_path_expr

    def get_world_poses(self, *args, **kwargs):
        """Positions and (x, y, z, w) orientations of the sensor bodies of all envs, read from the Newton state."""
        from isaaclab_newton.physics import NewtonManager

        pattern = re.compile(self._prim_path_expr)
        labels = NewtonManager.get_model().body_label
        bodies = [i for i, label in enumerate(labels) if pattern.fullmatch(label)]
        poses = wp.to_torch(NewtonManager.get_state_0().body_q)[bodies]
        return poses[:, :3], poses[:, 3:]


class GelSightSensor(SensorBase):
    cfg: GelSightSensorCfg

    def __init__(self, cfg: GelSightSensorCfg, gelpad_obj=None) -> None:
        # initialize base class
        super().__init__(cfg)
        self._check_gel_geometry()
        self._check_data_types()
        self._fit_marker_appearance()

        self._prim_view = None

        # sensor camera
        self.camera = None

        # object which represents the gelpad
        self.gelpad_obj = gelpad_obj

        self._indentation_depth: torch.tensor = None

        # simulation approaches for simulating GelSight sensor output
        self.optical_simulator: GelSightSimulator | None = None
        self.marker_motion_simulator: GelSightSimulator | None = None
        self.force_field_simulator: GelSightSimulator | None = None
        self.contact_simulator: GelSightSimulator | None = None
        self.compute_indentation_depth_func = None

        # Create empty variables for storing output data
        self._data = GelSightSensorData()
        self._data.output = dict.fromkeys(map(TactileOutput, self.cfg.data_types))

        # Flag to check that sensor is spawned.
        self._is_spawned = False

        # initialize classes for GelSight simulation approaches for simulating GelSight sensor output
        # (a slot whose cfg names an already created simulation class reuses that instance)
        self.optical_simulator = self._get_or_create_simulator(self.cfg.optical_sim_cfg)
        self.marker_motion_simulator = self._get_or_create_simulator(self.cfg.marker_motion_sim_cfg)
        self.force_field_simulator = self._get_or_create_simulator(self.cfg.force_field_sim_cfg)
        self.contact_simulator = self._get_or_create_simulator(self.cfg.contact_sim_cfg)

        # set how the indentation depth should be computed
        if (self.cfg.compute_indentation_depth_class) == "optical_sim" and (self.optical_simulator is not None):
            self.compute_indentation_depth_func = self.optical_simulator.compute_indentation_depth
        elif (self.cfg.compute_indentation_depth_class == "marker_motion_sim") and (
            self.marker_motion_simulator is not None
        ):
            self.compute_indentation_depth_func = self.marker_motion_simulator.compute_indentation_depth
        else:
            # use default implementation
            self.compute_indentation_depth_func = self.compute_indentation_depth

        self._check_camera_aspect_ratio()

        self._latency: FrameDelayBuffer | None = None
        if self.cfg.latency is not None:
            unknown = set(self.cfg.latency.data_types or []) - set(self.cfg.data_types)
            if unknown:
                raise ValueError(f"Latency is set for data types which are not in cfg.data_types: {sorted(unknown)}")

        # the end of the path, e.g. "Robot/gelsight_mini_case"
        self._debug_window = SensorDebugWindow("/".join(self.cfg.prim_path.split("/")[-2:]))
        self._set_debug_vis_flag = False
        self._debug_vis_is_initialized = False

    def _check_data_types(self):
        """Ensures that all requested outputs exist and that their simulators are configured."""
        unknown = [t for t in self.cfg.data_types if t not in set(TactileOutput)]
        if unknown:
            raise ValueError(f"Unknown data types: {unknown}. Valid are: {[str(t) for t in TactileOutput]}")
        if TactileOutput.MARKER_MOTION_IMAGE in self.cfg.data_types:
            if TactileOutput.MARKER_MOTION not in self.cfg.data_types:
                raise RuntimeError("Output [marker_motion_image] requires [marker_motion] in data_types.")
        if self.cfg.marker_cfg.augmentation is not None and TactileOutput.MARKER_MOTION not in self.cfg.data_types:
            raise RuntimeError("marker_cfg.augmentation requires [marker_motion] in data_types.")
        if self.cfg.tactile_image_augmentation is not None and not (
            {TactileOutput.TACTILE_RGB, TactileOutput.MARKER_MOTION_IMAGE} & set(self.cfg.data_types)
        ):
            raise RuntimeError(
                "tactile_image_augmentation requires [tactile_rgb] or [marker_motion_image] in data_types."
            )
        image_aug, marker_aug = self.cfg.tactile_image_augmentation, self.cfg.marker_cfg.augmentation
        if image_aug is not None and marker_aug is not None:
            for image_name, marker_name in (
                ("shift_x_px", "offset_x_px"),
                ("shift_y_px", "offset_y_px"),
                ("rotation_deg", "rotation_deg"),
            ):
                if getattr(image_aug, image_name) is not None and getattr(marker_aug, marker_name) is not None:
                    raise RuntimeError(
                        f"tactile_image_augmentation.{image_name} and marker_cfg.augmentation.{marker_name} would move"
                        " the markers twice. Set only one of them (the former also moves the images)."
                    )
        for data_type, slot in SIMULATED_OUTPUTS.items():
            if data_type in self.cfg.data_types and getattr(self.cfg, f"{slot}_sim_cfg") is None:
                raise RuntimeError(f"Output [{data_type}] not possible with given config: {slot}_sim_cfg = None")

    def _fit_marker_appearance(self):
        """Fits the dots of ``marker_motion_image`` to the marker image of the cfg, see ``marker_cfg.fit_image``."""
        marker_cfg = self.cfg.marker_cfg
        if (
            TactileOutput.MARKER_MOTION_IMAGE in self.cfg.data_types
            and marker_cfg.fit_image
            and marker_cfg.positions_are_image()
        ):
            values = marker_cfg.fit_appearance()
            logger.info(f"Fitted the marker dots to '{marker_cfg.positions}': {values}")

    def _get_or_create_simulator(self, sim_cfg: GelSightSimulatorCfg | None) -> GelSightSimulator | None:
        """Returns the simulator for a cfg slot, reusing an existing instance of the same simulation class."""
        if sim_cfg is None:
            return None
        for simulator in (
            self.optical_simulator,
            self.marker_motion_simulator,
            self.force_field_simulator,
            self.contact_simulator,
        ):
            if simulator is not None and type(simulator) is sim_cfg.simulation_approach_class:
                return simulator
        return sim_cfg.simulation_approach_class(sensor=self, cfg=sim_cfg)

    @property
    def simulators(self) -> list[GelSightSimulator]:
        """The distinct simulators of this sensor (a simulator used for several outputs appears once)."""
        unique_simulator = []
        for simulator in (
            self.optical_simulator,
            self.marker_motion_simulator,
            self.force_field_simulator,
            self.contact_simulator,
        ):
            if simulator is not None and all(simulator is not s for s in unique_simulator):
                unique_simulator.append(simulator)
        return unique_simulator

    def _check_camera_aspect_ratio(self):
        """Ensures the sensor camera has the aspect ratio of the real tactile image (``reference_img_res``).

        The renderer uses square pixels: with another aspect ratio the view height follows from the view width and
        the resolution aspect, so the camera would not see the configured physical area (``view_height_m``).
        A different output shape is fine, but has to be set via the simulation approach (e.g. ``tactile_img_res``),
        which resizes the rendered height map.
        """
        cam_w, cam_h = self.cfg.sensor_camera_cfg.resolution
        ref_w, ref_h = self.cfg.sensor_camera_cfg.reference_img_res
        expected_h = cam_w * ref_h / ref_w
        if abs(cam_h - expected_h) > 1.0:  # tolerance for integer rounding, e.g. 43x32 for 4:3
            raise ValueError(
                f"Sensor camera resolution {cam_w}x{cam_h} must have the aspect ratio of reference_img_res"
                f" {ref_w}x{ref_h} (expected height ~{expected_h:.1f} px for width {cam_w}). Otherwise the camera"
                " does not see the configured physical view. To get a different output shape, set the resolution"
                " of the simulation approach (e.g. tactile_img_res) instead."
            )

    def __del__(self):
        """Unsubscribes from callbacks."""
        # unsubscribe callbacks
        super().__del__()

    # def __str__(self) -> str:
    #     """Returns: A string containing information about the instance."""
    #     # message for class
    #     return (
    #         f"Gelsight Mini @ '{self.cfg.prim_path}': \n"
    #         f"\tdata types   : {list(self._data.output)} \n"
    #         f"\tupdate period (s): {self.cfg.update_period}\n"
    #         f"\tframe        : {self.frame}\n"
    #         f"\camera resolution        : {self.camera_resolution}\n"
    #         f"\ttactile resolution        : {self.tactile_image_resolution}\n"
    #         f"\twith shadows        : {self._simulate_shadows}\n"
    #         # f"\tposition     : {self._data.position} \n"
    #         # f"\torientation  : {self._data.orientation} \n"
    #     )

    """
    Properties
    """

    @property
    def data(self) -> GelSightSensorData:
        """Data related to Camera sensor."""
        # update sensors if needed
        self._update_outdated_buffers()
        return self._data

    @property
    def frame(self) -> torch.tensor:
        """Frame number when the measurement took place."""
        return self._frame

    @property
    def tactile_image_shape(self) -> tuple[int, int, int]:
        """Shape of the simulated tactile RGB image, i.e. (height, width, channels)."""
        return (self.cfg.optical_sim_cfg.tactile_img_res[1], self.cfg.optical_sim_cfg.tactile_img_res[0], 3)

    @property
    def camera_resolution(self) -> tuple[int, int]:
        """The resolution (width x height) of the camera used by this sensor."""
        return self.cfg.sensor_camera_cfg.resolution[0], self.cfg.sensor_camera_cfg.resolution[1]  # type: ignore

    @property
    def indentation_depth(self):
        """How deep objects are inside the gel pad of the sensor.

        Units are in millimeter.
        """
        return self._indentation_depth

    @property
    def latency_lags(self) -> torch.Tensor | None:
        """Current lag of each env in frames, shape (num_envs,). None without ``cfg.latency``.

        Can be read, e.g. as privileged observation, or overwritten in place (up to the upper limit of
        ``cfg.latency.lag_range``). New values are drawn on reset.
        """
        return None if self._latency is None else self._latency.lags

    @property
    def prim_view(self):
        return self._prim_view

    """
    Operations
    """

    # MARK: reset
    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None):
        """Resets the sensor: the ``env_ids`` envs show no contact until their next update.

        Their height maps and indentation depths are zero and the simulated outputs hold the no-contact state, also if
        :attr:`data` is read before the next :meth:`update`. The camera still sees the state before the reset until the
        simulation renders again.
        """
        # reset the timestamps
        super().reset(env_ids, env_mask)
        # resolve the envs to reset to indices
        # note: cannot do smart indexing here since we do a for loop over data.
        if env_mask is not None:
            env_ids = wp.to_torch(env_mask).nonzero().flatten().to(self._device)
        elif env_ids is None:
            env_ids = self._ALL_INDICES  # type: ignore
        elif isinstance(env_ids, slice):
            env_ids = self._ALL_INDICES[env_ids]

        # reset camera (only these envs: the camera shares the sensor's timestamps)
        if self.camera is not None:
            self.camera.reset(env_ids)

        # reset the buffer
        # self._data.position = None
        # self._data.orientation = None
        # self._data.image_resolution = self.image_resolution

        self._indentation_depth[env_ids] = 0

        if self._latency is not None:
            self._latency.reset(env_ids)

        # reset height map
        self._data.output[TactileOutput.HEIGHT_MAP][env_ids] = 0
        # torch.zeros(
        #     (env_ids.size(), self.camera_cfg.height, self.camera_cfg.width),
        #     device=self.cfg.device
        # )

        # if self._interpolate_height_map:
        #     resized = F.resize(self._data.output[TactileOutput.HEIGHT_MAP], (self.taxim.sensor_params.height,self.taxim.sensor_params.width))
        #     #TODO should I compute press depth after interpolation or before?
        #     self._data.output[TactileOutput.HEIGHT_MAP] = resized

        if TactileOutput.CAMERA_DEPTH in self.cfg.data_types:
            self._data.output[TactileOutput.CAMERA_DEPTH][env_ids] = 0

        # reset every simulator once (one instance can serve several outputs). Each writes the no-contact state into
        # the env_ids rows of its output buffers (no re-simulation, other envs stay untouched).
        for simulator in self.simulators:
            simulator.reset(env_ids)
        if self._marker_augmentation is not None:
            self._marker_augmentation.reset(env_ids)
        if self._image_augmentation is not None:
            self._image_augmentation.reset(env_ids)
        self._publish_outputs(env_ids)

        # SensorBase marks reset envs as outdated, i.e. the next access of the data would simulate them again, from the
        # camera image before the reset. They are due again with the next update.
        is_outdated = wp.to_torch(self._is_outdated)
        is_outdated[torch.as_tensor(env_ids, device=is_outdated.device)] = False
        self._reset_pending[torch.as_tensor(env_ids, device=self._reset_pending.device)] = True

        # Reset the frame count
        self._frame[env_ids] = 0

    def _requested_simulated_outputs(self) -> list[tuple[str, GelSightSimulator]]:
        """Requested outputs that a simulation approach produces, as ``(data_type, simulator)`` pairs.

        ``data_type`` is the output's name, not its buffer; the buffers are in ``self._data.output[data_type]``.
        Camera-based outputs are not included (see :data:`SIMULATED_OUTPUTS`).
        """
        return [
            (data_type, getattr(self, f"{slot}_simulator"))
            for data_type, slot in SIMULATED_OUTPUTS.items()
            if data_type in self.cfg.data_types
        ]

    def _allocate_simulator_output(self, data_type: str, simulator: GelSightSimulator):
        """Allocates the output buffer of ``data_type`` on the sensor's device and hands it to its simulator."""
        shape = simulator.get_output_shape(data_type)
        if isinstance(shape, dict):  # e.g. force_field: one tensor per key
            buffer = {key: torch.zeros((self._num_envs, *s), device=self._device) for key, s in shape.items()}
        else:
            buffer = torch.zeros((self._num_envs, *shape), device=self._device)
        self._data.output[data_type] = buffer
        simulator.set_output_buffer(data_type, buffer)

    def get_clean_output(self, data_type: str) -> torch.Tensor:
        """``tactile_rgb`` or ``marker_motion`` without augmentation, e.g. for a privileged critic. Do not modify it.

        For outputs which are not augmented, this is the output itself. The clean version of an augmented output is not
        delayed by the latency.
        """
        self._update_outdated_buffers()
        return self._clean_buffer(data_type)

    def _clean_buffer(self, data_type: str) -> torch.Tensor:
        """The buffer the simulator writes into: the output itself, unless it is augmented."""
        return self._clean_outputs.get(data_type, self._data.output[data_type])

    def _publish_outputs(self, env_ids: Sequence[int] | slice):
        """Writes the augmented outputs and ``marker_motion_image`` of the envs ``env_ids``."""
        data_types = self.cfg.data_types
        motion = None
        if TactileOutput.MARKER_MOTION in data_types:
            motion = self._clean_buffer(TactileOutput.MARKER_MOTION)
            if self._marker_augmentation is not None:
                motion = self._marker_augmentation.apply_layout(motion)

        # the augmentations process all envs, only the rows env_ids are written
        if self._image_augmentation is not None and TactileOutput.TACTILE_RGB in data_types:
            images = self._image_augmentation(self._clean_buffer(TactileOutput.TACTILE_RGB))
            self._data.output[TactileOutput.TACTILE_RGB][env_ids] = images[env_ids]

        if TactileOutput.MARKER_MOTION_IMAGE in data_types:
            # current markers as dots onto tactile_rgb, or onto white without it
            out = self._data.output[TactileOutput.MARKER_MOTION_IMAGE]
            rows = env_ids if self._image_augmentation is None else slice(None)
            if TactileOutput.TACTILE_RGB in data_types:
                background = self._clean_buffer(TactileOutput.TACTILE_RGB)[rows]
            else:
                background = torch.ones_like(out[rows])
            image = render_marker_image(
                motion[rows],
                background,
                self.cfg.marker_motion_sim_cfg.tactile_img_res,
                self.cfg.marker_cfg.image,
                height_map=self._data.output[TactileOutput.HEIGHT_MAP][rows],
            )
            # augmented as a whole, so that the dots change like the rest of the image
            if self._image_augmentation is not None:
                image = self._image_augmentation(image)[env_ids]
            out[env_ids] = image

        if TactileOutput.MARKER_MOTION in self._clean_outputs:
            # the images above are transformed as a whole, the positions have to follow
            if self._image_augmentation is not None and self._image_augmentation.is_geometric:
                motion = self._move_with_images(motion)
            if self._marker_augmentation is not None:
                self._marker_positions[env_ids] = motion[env_ids, 1]
                motion, _ = self._marker_augmentation.apply_tracking(motion)
            self._data.output[TactileOutput.MARKER_MOTION][env_ids] = motion[env_ids]

    @property
    def marker_positions(self) -> torch.Tensor:
        """Positions (num_envs, M, 2) of the marker dots in the images, in the pixels of ``marker_motion``.

        Unlike ``marker_motion[:, 1]``, without the tracker errors of ``marker_cfg.augmentation``.
        """
        motion = self.data.output[TactileOutput.MARKER_MOTION]
        return motion[:, 1] if self._marker_positions is None else self._marker_positions

    def _move_with_images(self, marker_motion: torch.Tensor) -> torch.Tensor:
        """Applies shift, rotation and scale of ``tactile_image_augmentation`` to marker positions."""
        res = marker_res = self.cfg.marker_motion_sim_cfg.tactile_img_res
        for data_type in (TactileOutput.TACTILE_RGB, TactileOutput.MARKER_MOTION_IMAGE):
            if data_type in self.cfg.data_types:
                height, width = self._data.output[data_type].shape[1:3]
                res = (width, height)
                break
        # the augmentation works in pixels of the images, which can have another size than the marker positions refer to
        scale = marker_motion.new_tensor([res[0] / marker_res[0], res[1] / marker_res[1]])
        points = (marker_motion + 0.5) * scale - 0.5
        return (self._image_augmentation.transform_points(points, res) + 0.5) / scale - 0.5

    def compute_indentation_depth(self):
        """Computes the indentation depth by taking the minimum value of the height map.

        The height map format is as follow:
        - value 0 is at the gelpad's highest point (= no indentation)
        - value min(height_map) is the point closest to sensor camera, i.e. the point with the biggest indentation depth
        """
        height_map = self._data.output[TactileOutput.HEIGHT_MAP]
        self._indentation_depth[:] = -height_map.amin((1, 2))
        return self._indentation_depth

    ####
    # Implementation of abstract methods of base sensor class
    def _resolve_gelpad_obj(self):
        """Looks up the UIPC gelpad object via ``cfg.gelpad_prim_path``, unless one was passed to the constructor.

        Rigid gelpads have no UIPC object. Simulators which need one raise if ``gelpad_obj`` stays None.
        """
        if self.gelpad_obj is not None or not self.cfg.gelpad_prim_path:
            return
        # lazy import: tacex works without tacex_uipc
        try:
            from tacex_uipc import UipcSim
        except ImportError:
            return

        uipc_sim = UipcSim.instance()
        if uipc_sim is None:
            return
        for obj in uipc_sim.uipc_objects:
            if obj.cfg.prim_path == self.cfg.gelpad_prim_path:
                self.gelpad_obj = obj
                return

    def set_gelpad_visibility(self, visible: bool):
        """Shows or hides the gelpad meshes below ``cfg.gelpad_prim_path``. Can be called while the simulation runs.

        Collisions are not affected. Shown pads are also seen by the sensor camera.

        Args:
            visible: Whether the gelpad meshes are drawn.
        """
        if not self.cfg.gelpad_prim_path:
            raise ValueError(f"GelSightSensor `{self.cfg.prim_path}`: set `gelpad_prim_path` to show or hide the gelpad.")
        gelpads = sim_utils.find_matching_prims(self.cfg.gelpad_prim_path, stage=self.stage)
        if not gelpads:
            raise ValueError(f"No prim found for gelpad_prim_path '{self.cfg.gelpad_prim_path}'.")
        visibility = UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible
        for gelpad in gelpads:
            for prim in Usd.PrimRange(gelpad):
                if prim.IsA(UsdGeom.Gprim):
                    UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(visibility)

    ####
    # MARK: _init_impl
    def _initialize_impl(self):
        """Initializes the sensor handles and internal buffers."""
        print(f"Initializing GelSight Sensor `{self.cfg.prim_path}`...")

        # Initialize parent class
        super()._initialize_impl()

        # NOTE: use Isaac Lab's view, not isaacsim.core.prims.XFormPrim. The Isaac Sim view registers a prim-deletion
        # callback that cannot be deregistered; once the view is dropped, the next prim deletion (e.g. the camera's
        # annotator detach on env close) hits a dead weakref and Kit terminates.
        try:
            self._prim_view = FrameView(
                self.cfg.prim_path, device=self._device, validate_xform_ops=False, stage=self.stage
            )
        except ValueError:  # Newton: the sensor prim is a physics body
            self._prim_view = _PrimPathView(self.cfg.prim_path, self.stage, self._num_envs)
        # Check that sizes are correct
        if self._prim_view.count != self._num_envs:
            raise RuntimeError(
                f"Number of sensor prims in the view ({self._prim_view.count}) does not match"
                f" the number of environments ({self._num_envs})."
            )

        # set device, if specified (per default the same as the simulation)
        if self.cfg.device is not None:
            self._device = self.cfg.device

        # Create all env_ids buffer
        self._ALL_INDICES = torch.arange(self._num_envs, device=self._device, dtype=torch.long)
        # Create frame count buffer
        self._frame = torch.zeros(self._num_envs, device=self._device, dtype=torch.long)

        self._indentation_depth = torch.zeros((self._num_envs), device=self._device)
        # envs which were reset and have not been updated since
        self._reset_pending = torch.zeros(self._num_envs, dtype=torch.bool, device=self._device)

        # need to initialize the camera manually, since its not part of the scene cfg
        self.camera = self._create_tiled_camera()
        self.camera._initialize_impl()
        self.camera._is_initialized = True

        self._data.output[TactileOutput.HEIGHT_MAP] = torch.zeros(
            (self._num_envs, self.camera_cfg.height, self.camera_cfg.width), device=self.cfg.device
        )

        # Check that sensor has been spawned
        # if sensor_prim_path is None:
        #     if not self._is_spawned:
        #         raise RuntimeError("Initializing the camera failed! Please provide a valid argument for `prim_path`.")
        #     sensor_prim_path = self.prim_path

        # create buffers for output
        if TactileOutput.CAMERA_DEPTH in self.cfg.data_types:
            self._data.output[TactileOutput.CAMERA_DEPTH] = torch.zeros(
                (self._num_envs, self.camera_resolution[1], self.camera_resolution[0], 1),
                dtype=torch.uint8,
                device=self.cfg.device,
            )
        if TactileOutput.CAMERA_RGB in self.cfg.data_types:
            self._data.output[TactileOutput.CAMERA_RGB] = torch.zeros(
                (self._num_envs, self.camera_resolution[1], self.camera_resolution[0], 3), device=self.cfg.device
            )
        self._resolve_gelpad_obj()
        if self.cfg.gelpad_visible is not None:
            self.set_gelpad_visibility(self.cfg.gelpad_visible)

        # Initialize sim approaches
        # NOTE: important, that this happens after the height map buffer was created, because the simulators read it.
        # Each simulator is initialized once, even if it serves several outputs.
        for simulator in self.simulators:
            simulator._initialize_impl()

        # The sensor owns the simulator outputs: allocate them on the sensor's device (shapes from the simulators, which
        # may depend on their initialization, e.g. the number of force field points) and hand them over. The
        # simulators write into them in place; the no-contact state is written by reset() below.
        for data_type, simulator in self._requested_simulated_outputs():
            self._allocate_simulator_output(data_type, simulator)
        if TactileOutput.MARKER_MOTION_IMAGE in self.cfg.data_types:
            if TactileOutput.TACTILE_RGB in self.cfg.data_types:
                shape = self._data.output[TactileOutput.TACTILE_RGB].shape
            else:
                width, height = self.cfg.marker_motion_sim_cfg.tactile_img_res
                shape = (self._num_envs, height, width, 3)
            self._data.output[TactileOutput.MARKER_MOTION_IMAGE] = torch.zeros(shape, device=self._device)

        # augmented outputs: the simulator writes into a separate clean buffer, see _publish_outputs
        self._clean_outputs: dict[str, torch.Tensor] = {}
        self._marker_augmentation: MarkerAugmentation | None = None
        self._image_augmentation: TactileImageAugmentation | None = None
        augmented = []
        if self.cfg.marker_cfg.augmentation is not None:
            self._marker_augmentation = MarkerAugmentation(
                self.cfg.marker_cfg.augmentation, self._num_envs, self._device
            )
            augmented.append(TactileOutput.MARKER_MOTION)
        if self.cfg.tactile_image_augmentation is not None:
            self._image_augmentation = TactileImageAugmentation(
                self.cfg.tactile_image_augmentation, self._num_envs, self._device
            )
            if TactileOutput.TACTILE_RGB in self.cfg.data_types:
                augmented.append(TactileOutput.TACTILE_RGB)
            if self._image_augmentation.is_geometric:
                augmented.append(TactileOutput.MARKER_MOTION)
        for data_type, simulator in self._requested_simulated_outputs():
            if data_type in augmented:
                self._clean_outputs[data_type] = self._data.output[data_type].clone()
                simulator.set_output_buffer(data_type, self._clean_outputs[data_type])
        # where the dots of the gel really are, kept apart from the tracker errors of marker_motion
        self._marker_positions: torch.Tensor | None = None
        if self._marker_augmentation is not None and TactileOutput.MARKER_MOTION in self.cfg.data_types:
            self._marker_positions = self._data.output[TactileOutput.MARKER_MOTION][:, 1].clone()

        # Create all env_ids buffer
        self._ALL_INDICES = torch.arange(self._num_envs, device=self._device, dtype=torch.long)
        # Create frame count buffer
        self._frame = torch.zeros(self._num_envs, device=self._device, dtype=torch.long)

        if self.cfg.latency is not None:
            self._latency = FrameDelayBuffer(self._num_envs, tuple(self.cfg.latency.lag_range), self._device)

        # Reset internal buffers
        self.reset()

        # Create debug visualization
        self._initialize_debug_vis(self._initialize_debug_vis_flag)

        # todo print init data
        # print(self)

    # MARK: _update_buffers_impl
    def _update_buffers_impl(self, env_mask: wp.array):
        """Updates the internal buffer with the latest data from the sensor.

        This function reads ...

        """
        # -- pose
        # self._data.position = self._sensor_prim.GetAttribute("xformOp:translate").Get()
        # self._data.orientation = self._sensor_prim.GetAttribute(
        #     "xformOp:rotation"
        # ).Get()

        env_ids = wp.to_torch(env_mask).nonzero().flatten().to(self._device)
        # also called if the data is read and no env is due
        if len(env_ids) == 0:
            return

        self._frame[env_ids] += 1

        # The camera and the simulators overwrite the rows of all envs, but envs which are not due have to keep their
        # published (delayed) frame.
        published = []
        if self._latency is not None:
            idle = torch.ones(self._num_envs, dtype=torch.bool, device=self._device)
            idle[torch.as_tensor(env_ids, device=self._device)] = False
            idle = idle.nonzero().flatten()
            published = [
                (name, idle, buffer[idle.to(buffer.device)]) for name, buffer in self._delayed_buffers().items()
            ]

        # The camera and the simulators process all envs: keep the no-contact state of the envs which were reset and
        # are not due yet.
        self._reset_pending[torch.as_tensor(env_ids, device=self._reset_pending.device)] = False
        held = self._reset_pending.nonzero().flatten()
        held_outputs = self._copy_simulated_outputs(held)

        # -- update camera data
        if self.camera is not None:
            self.camera._timestamp = self._timestamp
            self.camera.update(dt=0.0, force_recompute=True)  # time comes from the parent sensor (synced above)

            if TactileOutput.CAMERA_DEPTH in self.cfg.data_types:
                self._get_camera_depth()

            if TactileOutput.CAMERA_RGB in self.cfg.data_types:
                self._data.output[TactileOutput.CAMERA_RGB][:] = self.camera.data.output["rgb"].torch

        if self.compute_indentation_depth_func is not None:
            # get height map and indentation depth data
            self._get_height_map()
            self._data.output[TactileOutput.HEIGHT_MAP][held.to(self._data.output[TactileOutput.HEIGHT_MAP].device)] = 0
            self._indentation_depth[:] = self.compute_indentation_depth_func()
            self._indentation_depth[held.to(self._indentation_depth.device)] = 0

        # the simulators write into the sensor's output buffers in place (see _allocate_simulator_output)
        requested_slots = {SIMULATED_OUTPUTS[data_type] for data_type, _ in self._requested_simulated_outputs()}
        for slot in SimulatorSlot:
            if slot in requested_slots:
                getattr(getattr(self, f"{slot}_simulator"), f"{slot}_simulation")()

        for buffer, index, values in held_outputs:
            buffer[index] = values
        # the held envs keep what reset() published
        self._publish_outputs(slice(None) if len(held) == 0 else (~self._reset_pending).nonzero().flatten())
        if TactileOutput.CAMERA_DEPTH in self.cfg.data_types:
            self._data.output[TactileOutput.CAMERA_DEPTH][
                held.to(self._data.output[TactileOutput.CAMERA_DEPTH].device)
            ] = 0

        # last step: everything above (e.g. the simulators) uses the current frame
        if self._latency is not None:
            buffers = self._delayed_buffers()
            self._latency.apply(buffers, torch.as_tensor(env_ids, device=self._device))
            for name, index, values in published:
                buffer = buffers[name]
                buffer[index.to(buffer.device)] = values.to(buffer.dtype)

    def _delayed_buffers(self) -> dict[str, torch.Tensor]:
        """The output tensors to which the latency applies, by name (dict outputs as ``data_type/key``)."""
        data_types = self.cfg.latency.data_types
        buffers = {}
        for data_type in self.cfg.data_types if data_types is None else data_types:
            output = self._data.output.get(data_type)
            if isinstance(output, dict):
                buffers.update({f"{data_type}/{key}": value for key, value in output.items()})
            elif isinstance(output, torch.Tensor):
                buffers[data_type] = output
        # delayed together with marker_motion
        if TactileOutput.MARKER_MOTION in buffers and self._marker_positions is not None:
            buffers["marker_positions"] = self._marker_positions
        return buffers

    def _copy_simulated_outputs(self, env_ids: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """``(buffer, index, values)`` of the rows ``env_ids`` of all simulated output buffers."""
        copies = []
        if len(env_ids) == 0:
            return copies
        for data_type, _ in self._requested_simulated_outputs():
            output = self._data.output[data_type]
            buffers = list(output.values()) if isinstance(output, dict) else [output]
            if data_type in self._clean_outputs:
                buffers.append(self._clean_outputs[data_type])
            for buffer in buffers:
                index = env_ids.to(buffer.device)
                copies.append((buffer, index, buffer[index].clone()))
        return copies

    def _simulators_with_requested_outputs(self) -> list[GelSightSimulator]:
        """Distinct simulators that produce at least one of the requested outputs (for debug visualization)."""
        # dict keeps the order and deduplicates by identity (simulators do not override __eq__/__hash__)
        return list[GelSightSimulator](dict.fromkeys(simulator for _, simulator in self._requested_simulated_outputs()))

    def _set_debug_vis_impl(self, debug_vis: bool):
        # we actually set the debug_vis in _initialize_impl, since we need the _prim_view, which
        # is only correctly initialized after _initialize_impl method (thats the case in ManagerBased workflow - in Direct workflow you can control it yourself)
        self._initialize_debug_vis_flag: bool = debug_vis
        # toggled at runtime, i.e. after _initialize_impl
        if getattr(self, "_debug_vis_is_initialized", False):
            for simulator in self._simulators_with_requested_outputs():
                simulator._set_debug_vis_impl(debug_vis)
            if not debug_vis:
                self._debug_window.destroy()
        elif debug_vis and getattr(self, "_prim_view", None) is not None:
            self._initialize_debug_vis(debug_vis)

    def _initialize_debug_vis(self, debug_vis: bool):
        """Creates the USD attributes of the sensor prims, which select the outputs shown in the debug window.

        In the Kit GUI, every sensor has a floating window in which the env and the outputs can be selected, see
        :class:`SensorDebugWindow`. The selection can also be set in code with the ``debug_<data_type>`` attributes.

        > Method has to be called after the prim_view was initialized.
        """
        # note: parent only deals with callbacks. not their visibility
        if debug_vis:
            # need to create the attribute for the debug_vis here since it depends on self._prim_view
            for prim in self._prim_view.prims:
                # one attribute per data type
                if TactileOutput.CAMERA_DEPTH in self.cfg.data_types:
                    attr = prim.CreateAttribute("debug_camera_depth", Sdf.ValueTypeNames.Bool)
                    attr.Set(False)
                if TactileOutput.CAMERA_RGB in self.cfg.data_types:
                    attr = prim.CreateAttribute("debug_camera_rgb", Sdf.ValueTypeNames.Bool)
                    attr.Set(False)
                if TactileOutput.HEIGHT_MAP in self.cfg.data_types:
                    attr = prim.CreateAttribute("debug_height_map", Sdf.ValueTypeNames.Bool)
                    attr.Set(False)

                if TactileOutput.MARKER_MOTION_IMAGE in self.cfg.data_types:
                    attr = prim.CreateAttribute("debug_marker_motion_image", Sdf.ValueTypeNames.Bool)
                    attr.Set(False)
                for data_type in SIMULATED_OUTPUTS:
                    if data_type in self.cfg.data_types:
                        attr = prim.CreateAttribute(f"debug_{data_type}", Sdf.ValueTypeNames.Bool)
                        attr.Set(False)

            for simulator in self._simulators_with_requested_outputs():
                simulator._set_debug_vis_impl(debug_vis)

            self._debug_vis_is_initialized = True

    def _debug_vis_callback(self, event):
        if not self._debug_vis_is_initialized:
            return

        self._log_debug_images_to_viewers()

        # outputs of the sensor itself, the simulators show their own
        output = self._data.output
        max_depth_mm = self.cfg.max_indentation_depth * 1000
        for name, value_range in (
            (TactileOutput.CAMERA_RGB, (0, 255)),
            (TactileOutput.CAMERA_DEPTH, (0, 255)),
            (TactileOutput.HEIGHT_MAP, (-max_depth_mm, 0)),
            (TactileOutput.MARKER_MOTION_IMAGE, (0, 1)),
        ):
            if name in self.cfg.data_types:
                self._debug_window.update(self._prim_view, name, lambda i: to_rgba(output[name][i], value_range))

        for simulator in self._simulators_with_requested_outputs():
            simulator._debug_vis_callback(event)

    def _log_debug_images_to_viewers(self):
        """Shows `tactile_rgb` in viewers with image support (Newton GL), see :class:`TactileViewerPanel`."""
        if TactileOutput.TACTILE_RGB not in self.cfg.data_types:
            return
        for visualizer in sim_utils.SimulationContext.instance().visualizers:
            viewer = getattr(visualizer, "_viewer", None)
            if not hasattr(viewer, "log_image"):
                continue
            # one panel per viewer, shared by all sensors
            if not hasattr(viewer, "_tactile_panel"):
                viewer._tactile_panel = TactileViewerPanel(viewer)
            viewer._tactile_panel.update(self)

    """
    Private Helper methods
    """
    # TODO implement
    # def _create_buffers(self):
    #     """Create buffers for storing data."""
    #     # create the data object
    #     # -- pose of the cameras
    #     self._data.pos_w = torch.zeros((self._prim_view.count, 3), device=self._device)
    #     self._data.quat_w_world = torch.zeros((self._prim_view.count, 4), device=self._device)
    #     # -- intrinsic matrix
    #     self._data.intrinsic_matrices = torch.zeros((self._prim_view.count, 3, 3), device=self._device)
    #     self._data.image_shape = self.image_shape
    #     # -- output data
    #     # lazy allocation of data dictionary
    #     # since the size of the output data is not known in advance, we leave it as None
    #     # the memory will be allocated when the buffer() function is called for the first time.
    #     self._data.output = TensorDict({}, batch_size=self._prim_view.count, device=self.device)
    #     self._data.info = [{name: None for name in self.cfg.data_types} for _ in range(self._prim_view.count)]

    # TODO implement properly
    # def _update_poses(self, env_ids: Sequence[int]):
    #     """Computes the pose of the camera in the world frame with ROS convention.

    #     This methods uses the ROS convention to resolve the input pose. In this convention,
    #     we assume that the camera front-axis is +Z-axis and up-axis is -Y-axis.

    #     Returns:
    #         A tuple of the position (in meters) and quaternion (w, x, y, z).
    #     """
    #     # check camera prim exists
    #     if len(self._sensor_prims) == 0:
    #         raise RuntimeError("Camera prim is None. Please call 'sim.play()' first.")

    #     # get the poses from the view
    #     poses, quat = self._prim_view.get_world_poses(env_ids)
    #     self._data.pos_w[env_ids] = poses
    #     self._data.quat_w_world[env_ids] = convert_orientation_convention(quat, origin="opengl", target="world")

    def _get_camera_depth(self):
        if self.camera is not None:
            # tiled camera data has the shape (num_cameras, height, width, num_channels)
            depth = self.camera.data.output["depth"].torch[:, :, :, :1]
            near, far = self.cfg.sensor_camera_cfg.clipping_range_m
            depth = torch.where(torch.isinf(depth), far, depth)
            # normalize the depth image in clipping range
            self._data.output[TactileOutput.CAMERA_DEPTH][:] = ((depth - near) / (far - near) * 255).type(torch.uint8)

        return self._data.output[TactileOutput.CAMERA_DEPTH]

    def _get_height_map(self):
        if self.camera is not None:
            self._data.output[TactileOutput.HEIGHT_MAP][:] = self.camera.data.output["depth"].torch[
                :, :, :, 0
            ]  # tiled camera gives us data with shape (num_cameras, height, width, num_channels),
            # clip camera values that are = inf
            self._data.output[TactileOutput.HEIGHT_MAP][torch.isinf(self._data.output[TactileOutput.HEIGHT_MAP])] = (
                self.cfg.sensor_camera_cfg.clipping_range_m[1]
            )
            # depth relative to the undeformed gel surface: 0 = no indentation, min(height_map) = biggest indentation.
            # Two subtractions (underside, then gelpad height) instead of one by get_gel_surface_to_camera_distance_m():
            # same value, but float32 rounds the sub-micrometer depth noise of the flat gel differently, and Taxim
            # amplifies that into visible background texture -> keeps the output bit-identical to earlier versions.
            self._data.output[TactileOutput.HEIGHT_MAP] -= self.cfg.gelpad_underside_to_camera_distance_m
            self._data.output[TactileOutput.HEIGHT_MAP] -= self.cfg.gelpad_dimensions.height

            self._data.output[TactileOutput.HEIGHT_MAP].clamp_(-self.cfg.gelpad_dimensions.height, 0)

            # default unit is meter -> convert to mm for optical sim
            self._data.output[TactileOutput.HEIGHT_MAP] *= 1000

            return self._data.output[TactileOutput.HEIGHT_MAP]
        else:
            # not setting camera cfg means "no need for camera"
            # e.g. use soft body deformation as height map? -> not implemented yet
            # or that we dont need a height map in general
            pass

    def _check_gel_geometry(self):
        """Warns about sensor camera settings that do not match the gel geometry."""
        cam_cfg = self.cfg.sensor_camera_cfg
        if cam_cfg is None:
            return
        gel_surface = self.cfg.get_gel_surface_to_camera_distance_m()
        if cam_cfg.clipping_range_m[1] < gel_surface - 1e-6:
            logger.warning(
                f"Sensor camera far clipping plane ({cam_cfg.clipping_range_m[1]} m) is in front of the gel surface"
                f" ({gel_surface} m = gelpad_underside_to_camera_distance_m + gelpad height): the undeformed gel"
                " reads as indented."
            )

    def _create_tiled_camera(self) -> Camera:
        prim_path = self.cfg.prim_path + f"/{self.cfg.sensor_camera_cfg.prim_name}"
        # delete existing camera prim
        # sim_utils.delete_prim(prim_path)

        if self.cfg.sensor_camera_cfg.update_period != self.cfg.update_period:
            logger.warning(
                f"Sensor camera configuration update period ({self.cfg.sensor_camera_cfg.update_period}) is not equal"
                f" to sensor update period ({self.cfg.update_period}), changing camera update period to match sensor"
                " update perod."
            )
            self.cfg.sensor_camera_cfg.update_period = self.cfg.update_period

        # The physical width/height of the viewable area at the undeformed gel surface (in meters).
        view_width_m = self.cfg.sensor_camera_cfg.view_width_m
        view_height_m = self.cfg.sensor_camera_cfg.view_height_m
        # The view is defined at the gel surface (mm_per_pixel is measured on real images of it), so the (undeformed)
        # gel surface is the focus distance. With f_stop = 0 (PinholeCameraCfg default) focusing is off: the USD
        # focus distance does not change the image, it is only the reference distance for the aperture calculation.
        focus_distance_m = self.cfg.get_gel_surface_to_camera_distance_m()

        focal_length = self.cfg.sensor_camera_cfg.focal_length_cm

        # Calculate aperture using the pinhole camera ratio:
        # aperture / focal_length = view_width / focus_distance
        horizontal_aperture = (view_width_m * focal_length) / focus_distance_m
        vertical_aperture = (view_height_m * focal_length) / focus_distance_m

        data_types = list(self.cfg.sensor_camera_cfg.data_types)
        if TactileOutput.CAMERA_RGB in self.cfg.data_types and "rgb" not in data_types:
            data_types.append("rgb")

        self.camera_cfg: CameraCfg = CameraCfg(
            prim_path=prim_path,
            update_period=self.cfg.sensor_camera_cfg.update_period,
            offset=CameraCfg.OffsetCfg(
                pos=self.cfg.sensor_camera_cfg.camera_pos_offset,
                rot=self.cfg.sensor_camera_cfg.camera_rot_offset,
                convention="opengl",
            ),  # need to use opengl convention, since IsaacLab converts it into the opengl convention for the camera -> x and y are switched
            width=self.cfg.sensor_camera_cfg.resolution[0],
            height=self.cfg.sensor_camera_cfg.resolution[1],
            data_types=data_types,
            update_latest_camera_pose=self.cfg.sensor_camera_cfg.update_latest_camera_pose,  # True is needed for FEM based marker sim
            spawn=sim_utils.PinholeCameraCfg(
                # use user-defined focal length to set proper zoom factor
                focal_length=focal_length,
                focus_distance=focus_distance_m,
                horizontal_aperture=horizontal_aperture,
                vertical_aperture=vertical_aperture,
                clipping_range=self.cfg.sensor_camera_cfg.clipping_range_m,
            ),
            depth_clipping_behavior="max",
        )
        if self.cfg.sensor_camera_cfg.raycast_surface is not None:
            # camera_cfg only describes the view here, no camera prim is created
            return RaycastCamera(self.cfg, self.camera_cfg, self.cfg.prim_path, self._num_envs, self._device)
        if self.cfg.sensor_camera_cfg.renderer_cfg is not None:
            self.camera_cfg.renderer_cfg = self.cfg.sensor_camera_cfg.renderer_cfg
        camera = Camera(cfg=self.camera_cfg)
        self._set_camera_scene_partition(prim_path)
        return camera

    def _set_camera_scene_partition(self, camera_prim_path: str):
        """Lets the camera see its env, if RTX scene partitioning is used.

        Isaac Lab tags the env prims and the cameras only when the first camera is initialized. A camera which is
        created afterwards (e.g. of a second sensor) would not see anything inside the envs.
        """
        for camera in sim_utils.find_matching_prims(camera_prim_path):
            parent = camera.GetParent()
            while parent:
                partition = parent.GetAttribute("primvars:omni:scenePartition")
                if partition and partition.Get():
                    camera.CreateAttribute(
                        "omni:scenePartition", Sdf.ValueTypeNames.Token, True, Sdf.VariabilityUniform
                    ).Set(partition.Get())
                    break
                parent = parent.GetParent()

    """
    Internal simulation callbacks.
    """

    def _invalidate_initialize_callback(self, event):
        """Invalidates the scene elements."""
        # call parent
        super()._invalidate_initialize_callback(event)
        # set all existing views to None to invalidate them
        self._prim_view = None

        if self.camera is not None:
            self.camera = None

        self._debug_window.destroy()
        self._debug_vis_is_initialized = False
