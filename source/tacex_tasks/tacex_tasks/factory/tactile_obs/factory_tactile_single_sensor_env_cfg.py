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

from tacex.simulation_approaches.gpu_taxim import TaximRandomizationCfg
from tacex_assets import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG
from tacex_assets.sensors.gelsight_mini import GELSIGHT_MINI_TAXIM_CFG

from ..factory_tasks_cfg import ASSET_DIR, FactoryTask, GearMesh, NutThread, PegInsert
from .factory_tactile_env_cfg import FactoryTactileEnvCfg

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
class FactoryTactileSingleEnvCfg(FactoryTactileEnvCfg):
    # Only use the right GelSight Mini Sensors
    gsmini_right = GELSIGHT_MINI_TAXIM_CFG.replace(
        prim_path="/World/envs/env_.*/Robot/gelsight_mini_case_right",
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
    # overwrite settings for optical sim
    gsmini_right.optical_sim_cfg = gsmini_right.optical_sim_cfg.replace(
        with_shadow=True,
        device="cuda",
        randomization=TaximRandomizationCfg(
            background_dir="outputs/backgrounds_random",
            contact_scale=(0.2, 0.5),
            blur_scale=(0.7, 1.5),
        ),
        tactile_img_res=(32, 24),
    )

    tactile_feature_extractor = TactileFeatureExtractorCfg(
        save_step_frequency=int(20.0 / (1 / 120)),  # safe after episode ended (with episode_length_s = 20.0)
        load_checkpoint=True,
    )


@configclass
class FactoryTaskPegInsertTactileSingleCfg(FactoryTactileSingleEnvCfg):
    task_name = "peg_insert"
    task = PegInsert()
    episode_length_s = 10.0


@configclass
class FactoryTaskGearMeshTactileSingleCfg(FactoryTactileSingleEnvCfg):
    task_name = "gear_mesh"
    task = GearMesh()
    episode_length_s = 20.0


@configclass
class FactoryTaskNutThreadTactileSingleCfg(FactoryTactileSingleEnvCfg):
    task_name = "nut_thread"
    task = NutThread()

    episode_length_s = 30.0


# --- Play scripts ---
@configclass
class FactoryTaskPegInsertTactileSinglePlayCfg(FactoryTactileSingleEnvCfg):
    debug_vis = True
    task_name = "peg_insert"
    task = PegInsert()
    episode_length_s = 10.0

    tactile_feature_extractor = TactileFeatureExtractorCfg(
        train=False,
        load_checkpoint=True,
    )


# --- Frozen, pretrained estimator
# Train the estimator with `scripts/tactile_pose` of TacEx-Sim2Real.
_NO_HELD_NOISE = [0.0, 0.0, 0.0]


@configclass
class FactoryTactilePoseEnvCfg(FactoryTactileSingleEnvCfg):
    """The estimator is pretrained and frozen, the policy observes its keypoints with additional errors.

    Set the checkpoint with ``env.tactile_feature_extractor.checkpoint_path``, its resolution is used for the sensor.
    """

    tactile_feature_extractor = TactileFeatureExtractorCfg(train=False, load_checkpoint=True)

    keypoint_bias_mm = 1.0
    keypoint_noise_mm = 0.3

    # no tilt: the Factory actions keep the gripper upright, i.e. the policy cannot compensate a tilted grasp
    grasp_ranges = (3.0, 3.0, 0.0)

    def __post_init__(self):
        # like the images the estimators are trained on
        self.gsmini_right.sensor_camera_cfg.resolution = (64, 48)
        self.gsmini_right.optical_sim_cfg.tactile_img_res = (64, 48)
        self.gsmini_right.optical_sim_cfg.randomization = TaximRandomizationCfg(
            contact_scale=(0.25, 0.6), blur_scale=(0.7, 1.5)
        )


@configclass
class FactoryTaskPegInsertTactilePoseCfg(FactoryTactilePoseEnvCfg):
    task_name = "peg_insert"
    task = PegInsert(held_asset_pos_noise=_NO_HELD_NOISE)
    episode_length_s = 10.0


@configclass
class FactoryTaskGearMeshTactilePoseCfg(FactoryTactilePoseEnvCfg):
    task_name = "gear_mesh"
    task = GearMesh(held_asset_pos_noise=_NO_HELD_NOISE)
    episode_length_s = 20.0


@configclass
class FactoryTaskNutThreadTactilePoseCfg(FactoryTactilePoseEnvCfg):
    task_name = "nut_thread"
    task = NutThread(held_asset_pos_noise=_NO_HELD_NOISE)
    episode_length_s = 30.0


_PLAY_SCENE = InteractiveSceneCfg(num_envs=4, env_spacing=2.0, clone_in_fabric=False, replicate_physics=True)


@configclass
class FactoryTaskPegInsertTactilePosePlayCfg(FactoryTaskPegInsertTactilePoseCfg):
    scene: InteractiveSceneCfg = _PLAY_SCENE
    debug_vis = True


@configclass
class FactoryTaskGearMeshTactilePosePlayCfg(FactoryTaskGearMeshTactilePoseCfg):
    scene: InteractiveSceneCfg = _PLAY_SCENE
    debug_vis = True


@configclass
class FactoryTaskNutThreadTactilePosePlayCfg(FactoryTaskNutThreadTactilePoseCfg):
    scene: InteractiveSceneCfg = _PLAY_SCENE
    debug_vis = True
