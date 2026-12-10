from isaaclab.utils import configclass

from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG
from tacex_uipc import UipcDeformableObjectCfg

from .factory_uipc_env_cfg import FactoryUipcTaskPegInsertCfg
from ..tactile_obs.feature_extractor import FEATURE_DIM, TactileFeatureExtractorCfg


# deformation colors + mesh edges on the UIPC gelpads (render only, the sensors only use depth)
GELPAD_DEFORMATION_VIS_CFG = UipcDeformableObjectCfg.DeformationVisCfg(
    quantity="displacement",
    colormap="turbo",
    show_edges=True,
    show_color_bar=False,
)

OBS_DIM_CFG = {
    "fingertip_pos": 3,
    "fingertip_pos_rel_fixed": 3,
    "fingertip_quat": 4,
    "ee_linvel": 3,
    "ee_angvel": 3,
    "tactile_keypoints": FEATURE_DIM,
}

STATE_DIM_CFG = {
    "fingertip_pos": 3,
    "fingertip_pos_rel_fixed": 3,
    "fingertip_quat": 4,
    "ee_linvel": 3,
    "ee_angvel": 3,
    "joint_pos": 7,
    "held_pos": 3,
    "held_pos_rel_fixed": 3,
    "held_quat": 4,
    "fixed_pos": 3,
    "fixed_quat": 4,
    "task_prop_gains": 6,
    "ema_factor": 1,
    "pos_threshold": 3,
    "rot_threshold": 3,
    "tactile_keypoints": FEATURE_DIM,
    "gt_keypoints": 6,  # 2 keypoints (fingertip frame, m)
}


@configclass
class ObsRandCfg:
    fixed_asset_pos = [0.001, 0.001, 0.001]


@configclass
class FactoryUipcTactileEnvCfg(FactoryUipcTaskPegInsertCfg):
    """UIPC peg insertion with simulated GelSight Mini sensors.

    The gelpads are FEM bodies (UIPC). The sensor cameras render the deformed gelpad meshes, Taxim turns the
    resulting height maps into tactile RGB images. The policy observations are the same as in the UIPC factory env,
    the tactile images are not observed.
    """

    # keypoint extractor
    debug_vis = False
    marker_offset: tuple = (0.0, 0.0, 0.0)
    """World frame shift of the keypoint markers away from the object."""

    contact_threshold: float = 0.5
    """Below this contact probability the keypoints of the observation are set to zero."""
    contact_depth_threshold_mm: float = 0.1
    """Indentation above which a sensor is in contact (label of the contact probability)."""

    observation_source: str = "estimator"
    """"estimator", or "ground_truth" to observe the true keypoints (baseline, same observation format)."""

    keypoint_bias_mm: float = 0.0
    """Max. error per axis added to both observed keypoints, constant during an episode. Stands in for the error of the
    estimator on the real sensor."""
    keypoint_noise_mm: float = 0.0
    """Standard deviation of the noise added to each observed keypoint coordinate in every step."""

    grasp_ranges: tuple[float, float, float] | None = None
    """Half ranges of the random in-hand pose: offset along the finger (mm), lateral offset in the gel plane (mm) and
    tilt in the gel plane (deg). None: only ``task.held_asset_pos_noise``, which should be zero otherwise."""

    debug_deformation_vis: bool = True
    """Color the gelpads by their deformation and draw their mesh edges."""

    # observation_space and state_space are computed from obs_order and state_order
    obs_order: list = [
        "fingertip_pos_rel_fixed",
        "fingertip_quat",
        "ee_linvel",
        "ee_angvel",
        "tactile_keypoints",
    ]
    obs_dim_cfg = OBS_DIM_CFG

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
        "tactile_keypoints",
        "gt_keypoints",
    ]
    state_dim_cfg = STATE_DIM_CFG

    obs_rand: ObsRandCfg = ObsRandCfg()
    episode_length_s = 10.0  # Probably need to override.

    # Sensor setup
    gsmini_left = GELSIGHT_MINI_TAXIM_CFG.replace(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_left",
        sensor_camera_cfg=GELSIGHT_MINI_TAXIM_CFG.SensorCameraCfg(
            prim_name="Camera",
            update_period=0,
            resolution=(32, 24),
            data_types=["depth"],
            clipping_range_m=(0.024, 0.034),
        ),
        device="cuda",
        debug_vis=True,
        marker_motion_sim_cfg=None,
        data_types=["tactile_rgb"],
    )
    gsmini_left.optical_sim_cfg = gsmini_left.optical_sim_cfg.replace(
        with_shadow=False,
        device="cuda",
        tactile_img_res=(32, 24),
    )
    gsmini_right = gsmini_left.copy().replace(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_right",
    )

    tactile_feature_extractor = TactileFeatureExtractorCfg(
        save_step_frequency=int(episode_length_s / (1 / 120)),  # save after each episode
    )

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1  # FEM gelpads are expensive
        # keep render_interval = 1: the reset steps (`step_sim_no_action`) render every step, with a larger interval
        # each of them advances the simulation several times
        for gelpad_cfg in self.robot.uipc_objects.values():
            gelpad_cfg.debug_deformation_vis = self.debug_deformation_vis
            gelpad_cfg.deformation_vis_cfg = GELPAD_DEFORMATION_VIS_CFG
