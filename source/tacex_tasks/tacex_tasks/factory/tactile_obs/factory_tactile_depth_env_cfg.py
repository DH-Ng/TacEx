"""Factory tasks whose policy observes tactile contact depth maps or masks."""

from isaaclab.utils import configclass

from tacex import GelSightLatencyCfg
from tacex.simulation_approaches.contact import ContactRandomizationCfg, ContactSimulatorCfg

from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG

from ..factory_tasks_cfg import GearMesh, NutThread, PegInsert
from .factory_tactile_env_cfg import OBS_DIM_CFG, STATE_DIM_CFG, FactoryTactileEnvCfg
from .feature_extractor_tactile_rgb_images import TactileRGBFeatureExtractorCfg

_CONTACT_SIM_CFG = ContactSimulatorCfg(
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

# contact outputs only: no tactile image is simulated
_SENSOR_CFG = GELSIGHT_MINI_TAXIM_CFG.replace(
    prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_left",
    sensor_camera_cfg=GELSIGHT_MINI_TAXIM_CFG.SensorCameraCfg(
        prim_name="Camera",
        update_period=0,
        resolution=(32, 24),
        data_types=["depth"],
        clipping_range_m=(0.024, 0.034),
    ),
    # one frame per observation (the sensor is only read there), which is the unit of the latency
    update_period=0.0,
    data_types=["contact_depth", "contact_mask"],
    contact_sim_cfg=_CONTACT_SIM_CFG,
    optical_sim_cfg=None,
    marker_motion_sim_cfg=None,
    compute_indentation_depth_class="default",
    latency=GelSightLatencyCfg(lag_range=(0, 1)),
    device="cuda",
    debug_vis=True,
)


@configclass
class FactoryTactileDepthEnvCfg(FactoryTactileEnvCfg):
    obs_order: list = [
        "fingertip_pos_rel_fixed",
        "fingertip_quat",
        "ee_linvel",
        "ee_angvel",
        "tactile_features",
    ]
    obs_dim_cfg = OBS_DIM_CFG | {"tactile_features": 9}

    state_order: list = [
        "fingertip_pos",
        "fingertip_quat",
        "ee_linvel",
        "ee_angvel",
        "joint_pos",
        "held_pos",
        "held_pos_rel_fixed",
        "held_quat",
        "fixed_pos",
        "fixed_quat",
        "tactile_features",
        "gt_keypoints",
    ]
    state_dim_cfg = STATE_DIM_CFG | {"tactile_features": 9}

    gsmini_left = _SENSOR_CFG.copy()
    gsmini_right = _SENSOR_CFG.replace(prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_right")
    """The latency lags of the right sensor follow the ones of the left sensor."""

    tactile_mode: str = "depth"
    """"depth": contact depth, normalized with ``max_depth_mm``. "mask": 1 where in contact."""
    max_depth_mm: float = 2.5
    """Contact depth which is mapped to 1 in "depth" mode (larger depths are clipped)."""

    tactile_depth_feature_extractor = TactileRGBFeatureExtractorCfg(
        write_image_to_file=False,
        save_step_frequency=1200,
    )


@configclass
class FactoryTaskPegInsertTactileDepthCfg(FactoryTactileDepthEnvCfg):
    task_name = "peg_insert"
    task = PegInsert()
    episode_length_s = 10.0


@configclass
class FactoryTaskGearMeshTactileDepthCfg(FactoryTactileDepthEnvCfg):
    task_name = "gear_mesh"
    task = GearMesh()
    episode_length_s = 20.0


@configclass
class FactoryTaskNutThreadTactileDepthCfg(FactoryTactileDepthEnvCfg):
    task_name = "nut_thread"
    task = NutThread()
    episode_length_s = 30.0


@configclass
class FactoryTaskPegInsertTactileDepthPlayCfg(FactoryTaskPegInsertTactileDepthCfg):
    """Without randomization; keeps the latency. Loads the newest extractor checkpoint of its log dir."""

    gsmini_left = _SENSOR_CFG.replace(contact_sim_cfg=ContactSimulatorCfg())
    gsmini_right = _SENSOR_CFG.replace(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_right", contact_sim_cfg=ContactSimulatorCfg()
    )
    tactile_depth_feature_extractor = TactileRGBFeatureExtractorCfg(
        train=False,
        load_checkpoint=True,
        write_image_to_file=False,
    )
