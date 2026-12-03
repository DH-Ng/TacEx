# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass

from tacex_assets import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG
from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG

from ..factory_tasks_cfg import ASSET_DIR, FactoryTask, GearMesh, NutThread, PegInsert
from ..factory_ik_joint_control_env_cfg import FactoryIKJointControlEnvCfg

from .feature_extractor import FEATURE_DIM, TactileFeatureExtractorCfg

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
class FactoryTactileEnvCfg(FactoryIKJointControlEnvCfg):
    # keypoint markers, only needed for playing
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

    task_name: str = "peg_insert"  # peg_insert, gear_mesh, nut_thread
    task: FactoryTask = FactoryTask()
    obs_rand: ObsRandCfg = ObsRandCfg()

    episode_length_s = 10.0  # Probably need to override.

    # GelSight Mini Sensors
    gsmini_left = GELSIGHT_MINI_TAXIM_CFG.replace(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_left",
        sensor_camera_cfg=GELSIGHT_MINI_TAXIM_CFG.SensorCameraCfg(
            prim_name="Camera",
            update_period=0,
            resolution=(32, 24),  # 4:3 like the real image; tactile_img_res sets the output shape
            data_types=["depth"],
            clipping_range_m=(0.024, 0.034),
        ),
        device="cuda",
        debug_vis=True,  # for rendering sensor output in the gui
        # update Taxim cfg
        marker_motion_sim_cfg=None,
        data_types=["tactile_rgb"],  # marker_motion
    )
    # settings for optical sim
    gsmini_left.optical_sim_cfg = gsmini_left.optical_sim_cfg.replace(
        with_shadow=False,
        device="cuda",
        tactile_img_res=(32, 32),
    )
    gsmini_right = gsmini_left.copy().replace(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_right",
    )

    tactile_feature_extractor = TactileFeatureExtractorCfg(
        save_step_frequency=int(episode_length_s / (1 / 120)),  # save after each episode
    )


@configclass
class FactoryTaskPegInsertTactileCfg(FactoryTactileEnvCfg):
    task_name = "peg_insert"
    task = PegInsert()
    episode_length_s = 10.0


@configclass
class FactoryTaskGearMeshTactileCfg(FactoryTactileEnvCfg):
    task_name = "gear_mesh"
    task = GearMesh()
    episode_length_s = 20.0


@configclass
class FactoryTaskNutThreadTactileCfg(FactoryTactileEnvCfg):
    task_name = "nut_thread"
    task = NutThread()

    episode_length_s = 30.0


# --- Play scripts ---
@configclass
class FactoryTaskPegInsertTactilePlayCfg(FactoryTactileEnvCfg):
    debug_vis = True
    task_name = "peg_insert"
    task = PegInsert()
    episode_length_s = 10.0

    tactile_feature_extractor = TactileFeatureExtractorCfg(
        train=False,
        load_checkpoint=True,
    )
