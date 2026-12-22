# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""The grasped assembly tasks with tactile observations: the policy observes the keypoints of the held part.

Two keypoints on the part's axis (top and bottom end) are estimated in the TCP frame from the GelSight Minis, see
``tacex.tactile_pose``. The actor gets them in the observation group ``tactile``, the critic the true ones in addition.

The sensor cameras are rendered with Isaac RTX, i.e. these tasks need Isaac Sim, also with Newton physics.

The sensor configs are built in ``validate_config``, i.e. when the env is created: importing them loads ``pxr``, which
must not happen before Kit runs.
"""

from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.sensors import CameraCfg
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset

from tacex.tactile_pose import labels, load_model
from tacex.tactile_pose.estimator import TactileFeatureExtractorCfg, find_checkpoint

from .. import mdp
from .gear_mesh_env_cfg import GEAR_MESH_TASK, GearMeshEnvCfg
from .grasped_env_cfg import GraspedTaskCfg
from .nut_thread_env_cfg import NUT_THREAD_TASK, NutThreadEnvCfg
from .peg_insert_env_cfg import PEG_INSERT_TASK, PegInsertEnvCfg

_PEG_GRASP_Z = 0.045
"""Grasp height on the peg: its top end 5 mm above the gelpad centre, where the sensors see it. The position along the
axis cannot be observed without an end of the part on the gel."""


def gelsight_cfg(
    side: str,
    modality: str = "rgb",
    resolution: tuple[int, int] = (64, 48),
    randomize: bool = True,
    background_dir: str | None = None,
    depth_source: str = "rtx",
    debug_vis: bool = False,
):
    """Simulated GelSight Mini of one finger, ``side`` is "left" or "right". Call once Kit runs."""
    from tacex import GelSightLatencyCfg
    from tacex.simulation_approaches.contact import ContactRandomizationCfg, ContactSimulatorCfg
    from tacex.simulation_approaches.gpu_taxim import TaximRandomizationCfg
    from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG

    camera = GELSIGHT_MINI_TAXIM_CFG.SensorCameraCfg(
        prim_name="Camera",
        update_period=0,
        resolution=tuple(resolution),
        data_types=["depth"],
        clipping_range_m=(0.024, 0.034),
        raycast_surface="object" if depth_source == "raycast" else None,
    )
    kwargs = dict(
        prim_path="{ENV_REGEX_NS}/Robot/gelsight_mini_case_" + side,
        sensor_camera_cfg=camera,
        # one frame per observation (the sensor is only read there), which is the unit of the latency
        update_period=0.0,
        marker_motion_sim_cfg=None,
        device="cuda",
        debug_vis=debug_vis,
    )
    if modality == "rgb":
        optics = GELSIGHT_MINI_TAXIM_CFG.optical_sim_cfg.replace(
            with_shadow=True,
            tactile_img_res=tuple(resolution),
            randomization=TaximRandomizationCfg(
                contact_scale=(0.25, 0.6), blur_scale=(0.7, 1.5), background_dir=background_dir
            )
            if randomize
            else None,
        )
        return GELSIGHT_MINI_TAXIM_CFG.replace(data_types=["tactile_rgb"], optical_sim_cfg=optics, **kwargs)
    # contact outputs only: no tactile image is simulated
    contact = ContactSimulatorCfg(threshold_mm=0.15)
    if randomize:
        contact = ContactSimulatorCfg(
            threshold_mm=0.15,
            noise_std_mm=0.02,
            dropout_prob=0.02,
            randomization=ContactRandomizationCfg(
                gel_offset_mm=(-0.25, 0.1),
                threshold_mm=(0.1, 0.25),
                gain=(0.8, 1.2),
                shift_x_px=(-1.0, 1.0),
                shift_y_px=(-1.0, 1.0),
                rotation_deg=(-5.0, 5.0),
                scale=(0.95, 1.05),
            ),
        )
    return GELSIGHT_MINI_TAXIM_CFG.replace(
        data_types=[f"contact_{modality}"],
        contact_sim_cfg=contact,
        optical_sim_cfg=None,
        compute_indentation_depth_class="default",
        latency=GelSightLatencyCfg(lag_range=(0, 1)),
        **kwargs,
    )


@configclass
class TactileCfg:
    """Tactile observations. All fields can be overridden, e.g. ``env.tactile.sensors=both``."""

    object_name: str = "peg"
    """Held part, see ``tacex.tactile_pose.labels.OBJECTS``."""
    sensors: str = "right"
    """"right", "left" or "both"."""
    modality: str = "rgb"
    """"rgb" (tactile images), "depth" (contact depth) or "mask" (contact mask)."""
    observation_source: str = "estimator"
    """"estimator", or "ground_truth" to observe the true keypoints (baseline, same observation format)."""
    extractor: TactileFeatureExtractorCfg = TactileFeatureExtractorCfg()

    resolution: tuple[int, int] = (64, 48)
    """Image size (width, height). A loaded checkpoint overrides it with its own."""
    randomize: bool = True
    """Randomize the simulated sensor (optics, or the contact outputs)."""
    background_dir: str | None = None
    """No-contact images of real sensors to randomize over ("rgb" only)."""

    contact_threshold: float = 0.5
    """Below this contact probability the observed keypoints are zero."""
    contact_depth_threshold_mm: float = 0.1
    """Indentation above which a sensor is in contact (label of the contact probability)."""
    max_depth_mm: float = 2.5
    """Contact depth which is mapped to 1 in "depth" mode."""

    keypoint_bias_mm: float = 0.0
    """Largest error per axis added to the observed keypoints, constant during an episode. Stands in for the error
    of the estimator on the real sensor."""
    keypoint_noise_mm: float = 0.0
    """Standard deviation of the noise added to each observed keypoint coordinate in every step."""

    grasp_ranges: tuple[float, float, float] | None = None
    """Half ranges of the random in-hand pose at reset: offset along the finger (mm), lateral offset in the gel
    plane (mm) and tilt in the gel plane (deg). None: those of the task."""

    depth_source: str = "rtx"
    """"rtx" (sensor cameras, needs Isaac Sim) or "raycast" (Newton physics only, runs without Kit).

    "raycast" also needs ``env.render_marker=null``, else Kit is launched anyway.
    """
    sim_sensors: bool = True
    """False: the sensors in the scene are provided by the caller, e.g. real ones."""

    debug_vis: bool = False
    """Draw the estimated (blue) and true (red) keypoints and show the sensor outputs (Newton GL: tactile images)."""
    marker_offset: tuple[float, float, float] = (0.0, 0.15, 0.0)
    """Shift of the markers in the world [m]. Markers at the part would be seen by the sensor cameras."""

    @property
    def sensor_sides(self) -> tuple[str, ...]:
        return labels.SENSOR_SETS[self.sensors]


@configclass
class TactileObservationsCfg(ObsGroup):
    keypoints = ObsTerm(func=mdp.TactileKeypoints)


def _add_tactile(cfg) -> None:
    """Observations of the tactile variants, call at the end of ``__post_init__``."""
    cfg.observations.tactile = TactileObservationsCfg()
    cfg.observations.critic.true_keypoints = ObsTerm(func=mdp.true_keypoints)


def _apply_tactile(cfg) -> None:
    """Add the sensors and adjust the reset according to ``cfg.tactile``, including command line overrides."""
    tactile = cfg.tactile
    for name, value, allowed in (
        ("sensors", tactile.sensors, tuple(labels.SENSOR_SETS)),
        ("modality", tactile.modality, ("rgb", "depth", "mask")),
        ("depth_source", tactile.depth_source, ("rtx", "raycast")),
        ("observation_source", tactile.observation_source, ("estimator", "ground_truth")),
    ):
        if value not in allowed:
            raise ValueError(f"env.tactile.{name} must be one of {allowed}, got '{value}'.")

    # the sensors have to produce images like the ones the estimator was trained on
    if tactile.observation_source == "estimator":
        path = find_checkpoint(tactile.extractor, mdp.extractor_log_dir(cfg))
        if path is not None:
            tactile.resolution = load_model(path).res
    for side in ("left", "right"):
        sensor = None
        if tactile.sim_sensors and side in tactile.sensor_sides:
            sensor = gelsight_cfg(
                side, tactile.modality, tactile.resolution, tactile.randomize,
                tactile.background_dir, tactile.depth_source, tactile.debug_vis,
            )
        if tactile.sim_sensors:
            setattr(cfg.scene, f"gsmini_{side}", sensor)

    if tactile.grasp_ranges is not None and cfg.events.reset_strategies is not None:
        axial, lateral, tilt = tactile.grasp_ranges
        params = cfg.events.reset_strategies.params["reset_term"].params["terms"]["reset_held_asset"].params
        params["position_range"] = {"x": (-lateral / 1000, lateral / 1000), "z": (-axial / 1000, axial / 1000)}
        params["tilt_range"] = (-tilt * 3.14159265 / 180, tilt * 3.14159265 / 180)


# The launcher only enables rendering if it finds a camera in the config; the GelSight sensors create theirs themselves.
_RENDER_MARKER = CameraCfg(prim_path="/World/unused", spawn=None, width=1, height=1, data_types=["depth"])


@configclass
class PegInsertTactileEnvCfg(PegInsertEnvCfg):
    task: GraspedTaskCfg = PEG_INSERT_TASK.replace(grasp_point=Offset(pos=(0.0, 0.0, _PEG_GRASP_Z)))
    tactile: TactileCfg = TactileCfg(object_name="peg")
    render_marker: CameraCfg = _RENDER_MARKER

    def __post_init__(self) -> None:
        super().__post_init__()
        _add_tactile(self)

    def validate_config(self) -> None:
        super().validate_config()
        _apply_tactile(self)


@configclass
class GearMeshTactileEnvCfg(GearMeshEnvCfg):
    task: GraspedTaskCfg = GEAR_MESH_TASK
    tactile: TactileCfg = TactileCfg(object_name="gear")
    render_marker: CameraCfg = _RENDER_MARKER

    def __post_init__(self) -> None:
        super().__post_init__()
        _add_tactile(self)

    def validate_config(self) -> None:
        super().validate_config()
        _apply_tactile(self)


@configclass
class NutThreadTactileEnvCfg(NutThreadEnvCfg):
    task: GraspedTaskCfg = NUT_THREAD_TASK
    tactile: TactileCfg = TactileCfg(object_name="nut")
    render_marker: CameraCfg = _RENDER_MARKER

    def __post_init__(self) -> None:
        super().__post_init__()
        _add_tactile(self)

    def validate_config(self) -> None:
        super().validate_config()
        _apply_tactile(self)


def _frozen_estimator(object_name: str) -> TactileCfg:
    """A pretrained, frozen estimator; the policy observes its keypoints with additional errors."""
    return TactileCfg(
        object_name=object_name,
        extractor=TactileFeatureExtractorCfg(train=False, load_checkpoint=True),
        keypoint_bias_mm=1.0,
        keypoint_noise_mm=0.3,
        # no tilt: it is limited by the target box of the actions
        grasp_ranges=(3.0, 3.0, 0.0),
    )


@configclass
class PegInsertTactilePoseEnvCfg(PegInsertTactileEnvCfg):
    tactile: TactileCfg = _frozen_estimator("peg")


@configclass
class GearMeshTactilePoseEnvCfg(GearMeshTactileEnvCfg):
    tactile: TactileCfg = _frozen_estimator("gear")


@configclass
class NutThreadTactilePoseEnvCfg(NutThreadTactileEnvCfg):
    tactile: TactileCfg = _frozen_estimator("nut")
