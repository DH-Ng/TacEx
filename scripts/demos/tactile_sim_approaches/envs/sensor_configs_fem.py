"""Sensor cfg with the FEM marker motion simulation (needs tacex_uipc)."""

from tacex.simulation_approaches.fem_based import ManiSkillSimulatorCfg
from tacex.simulation_approaches.gpu_taxim import TaximSimulatorCfg

from tacex_assets import TACEX_SENSORS_DATA_DIR
from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_FEM_CFG

TAXIM_FEM_CFG = GELSIGHT_MINI_TAXIM_FEM_CFG.replace(
    prim_path="/World/envs/env_.*/Robot/gelsight_mini_case",
    gelpad_prim_path="/World/envs/env_.*/Robot/gelsight_mini_gelpad",
    sensor_camera_cfg=GELSIGHT_MINI_TAXIM_FEM_CFG.SensorCameraCfg(
        prim_name="Camera",
        update_period=0,
        resolution=(32, 24),
        data_types=["depth"],
        clipping_range_m=(0.024, 0.029),
    ),
    update_period=0.01,
    optical_sim_cfg=TaximSimulatorCfg(
        calib_folder_path=f"{TACEX_SENSORS_DATA_DIR}/GelSight_Mini/calibs/taxim/640x480",
        gelpad_height=GELSIGHT_MINI_TAXIM_FEM_CFG.gelpad_dimensions.height,
        gelpad_to_camera_min_distance=0.024,
        with_shadow=False,
        tactile_img_res=(320, 240),
        device="cuda",
    ),
    marker_motion_sim_cfg=ManiSkillSimulatorCfg(
        marker_interval_range=(2.0625, 2.0625),
        marker_rotation_range=0.0,
        marker_translation_range=(0.0, 0.0),
        marker_pos_shift_range=(0.0, 0.0),
        marker_random_noise=0.0,
        marker_lose_tracking_probability=0.0,
        normalize=False,
        marker_flow_size=128,
        tactile_img_res=(320, 240),
    ),
    compute_indentation_depth_class="optical_sim",
    device="cuda",
    data_types=["tactile_rgb", "marker_motion"],
)
