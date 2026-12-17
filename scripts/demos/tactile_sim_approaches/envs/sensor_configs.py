from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg

from tacex.simulation_approaches.fots import FOTSMarkerSimulatorCfg
from tacex.simulation_approaches.gpu_taxim import TaximSimulatorCfg
from tacex.simulation_approaches.tacsl import TacSLForceFieldCfg

from tacex_assets import TACEX_SENSORS_DATA_DIR
from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG, GELSIGHT_MINI_TAXIM_FOTS_CFG
from tacex_assets.sensors.gelsight_mini.gsmini_tacsl import GELSIGHT_MINI_TACSL_CFG, GELSIGHT_MINI_TACSL_SIM_CFG

TAXIM_CFG = GELSIGHT_MINI_TAXIM_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot/gelsight_mini_case",
    sensor_camera_cfg=GELSIGHT_MINI_TAXIM_CFG.SensorCameraCfg(
        prim_name="Camera",
        update_period=0,
        resolution=(320, 240),
        data_types=["depth"],
        clipping_range_m=(0.024, 0.029),
    ),
    update_period=0.01,
    optical_sim_cfg=TaximSimulatorCfg(
        calib_folder_path=f"{TACEX_SENSORS_DATA_DIR}/GelSight_Mini/calibs/taxim/640x480",
        gelpad_height=GELSIGHT_MINI_TAXIM_CFG.gelpad_dimensions.height,
        gelpad_to_camera_min_distance=0.024,
        with_shadow=False,
        tactile_img_res=(320, 240),
        device="cuda",
    ),
    marker_motion_sim_cfg=None,
    compute_indentation_depth_class="optical_sim",
    device="cuda",
    data_types=["tactile_rgb"],
)

TAXIM_FOTS_CFG = GELSIGHT_MINI_TAXIM_FOTS_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot/gelsight_mini_case",
    sensor_camera_cfg=GELSIGHT_MINI_TAXIM_FOTS_CFG.SensorCameraCfg(
        prim_name="Camera",
        update_period=0,
        resolution=(32, 24),
        data_types=["depth"],
        clipping_range_m=(0.024, 0.034),
    ),
    device="cuda",
    debug_vis=True,
    optical_sim_cfg=TaximSimulatorCfg(
        calib_folder_path=f"{TACEX_SENSORS_DATA_DIR}/GelSight_Mini/calibs/taxim/640x480",
        gelpad_height=GELSIGHT_MINI_TAXIM_FOTS_CFG.gelpad_dimensions.height,
        gelpad_to_camera_min_distance=0.024,
        with_shadow=False,
        tactile_img_res=(320, 240),
        device="cuda",
    ),
    marker_motion_sim_cfg=FOTSMarkerSimulatorCfg(
        lamb=[0.00125, 0.00021, 0.00038],
        pyramid_kernel_size=[51, 21, 11, 5],  # [11, 11, 11, 11, 11, 5],
        kernel_size=5,
        marker_params=FOTSMarkerSimulatorCfg.MarkerParams(
            num_markers_col=11, num_markers_row=9, num_markers=99, x0=15, y0=26, dx=26, dy=29
        ),
        tactile_img_res=(320, 240),
        device="cuda",
        frame_transformer_cfg=FrameTransformerCfg(
            prim_path="/World/envs/env_.*/Robot/gelsight_mini_gelpad",  # "/World/envs/env_.*/Robot/gelsight_mini_case",
            # you have to make sure that the asset frame center is correct, otherwise wrong shear/twist motions
            source_frame_offset=OffsetCfg(
                # rot=(0.0, 0.92388, -0.38268, 0.0) # values for the robot used here
            ),
            target_frames=[FrameTransformerCfg.FrameCfg(prim_path="/World/envs/env_.*/ball")],
            debug_vis=False,  # the sensor camera would render the markers
            visualizer_cfg=FRAME_MARKER_CFG.replace(
                # keep existing markers, only scale them down
                markers={
                    **FRAME_MARKER_CFG.markers,
                    "frame": FRAME_MARKER_CFG.markers["frame"].replace(scale=(0.01, 0.01, 0.01)),
                },
                prim_path="/Visuals/FrameTransformerForFots",
            ),
        ),
    ),
    data_types=["marker_motion", "tactile_rgb"],
)

# TacSL: optical (Taxim-style rendering of the height map) + force field (SDF penalty forces on the gelpad)
# The ball needs an SDF collision mesh for the force field, see envs/ball_roll_tacsl_env.py.
TACSL_SIM_CFG = GELSIGHT_MINI_TACSL_SIM_CFG.replace(
    force_field=TacSLForceFieldCfg(
        elastomer_prim_path_expr="/World/envs/env_.*/Robot/gelsight_mini_gelpad",
        contact_object_prim_path_expr="/World/envs/env_.*/ball",
        contact_normal_local=(0.0, 0.0, 1.0),  # gelpad mesh spans local z 0..4 mm, contact surface at +z
        tactile_array_size=(25, 20),  # points along gelpad x (long side, image width), y
        tactile_margin=0.002,
    ),
)

TACSL_CFG = GELSIGHT_MINI_TACSL_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot/gelsight_mini_case",
    sensor_camera_cfg=GELSIGHT_MINI_TACSL_CFG.SensorCameraCfg(
        prim_name="Camera",
        update_period=0,
        resolution=(320, 240),
        data_types=["depth"],
        clipping_range_m=(0.024, 0.029),
    ),
    update_period=0.01,
    optical_sim_cfg=TACSL_SIM_CFG,
    marker_motion_sim_cfg=None,
    force_field_sim_cfg=TACSL_SIM_CFG,  # same cfg object -> one TacSL simulator for both outputs
    compute_indentation_depth_class="default",
    device="cuda",
    data_types=["tactile_rgb", "force_field"],
)
