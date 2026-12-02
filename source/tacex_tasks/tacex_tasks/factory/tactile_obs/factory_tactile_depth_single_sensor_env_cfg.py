"""Factory tasks whose policy observes the contact depth map or mask of the right GelSight Mini only."""

from isaaclab.utils import configclass

from tacex.simulation_approaches.contact import ContactSimulatorCfg

from ..factory_tasks_cfg import GearMesh, NutThread, PegInsert
from .factory_tactile_depth_env_cfg import _SENSOR_CFG, FactoryTactileDepthEnvCfg
from .feature_extractor_tactile_rgb_images import TactileRGBFeatureExtractorCfg

_RIGHT_SENSOR_PRIM_PATH = "/World/envs/env_.*/Robot/gelsight_mini_case_right"


@configclass
class FactoryTactileDepthSingleEnvCfg(FactoryTactileDepthEnvCfg):
    gsmini_left = None
    gsmini_right = _SENSOR_CFG.replace(prim_path=_RIGHT_SENSOR_PRIM_PATH)

    tactile_depth_feature_extractor = TactileRGBFeatureExtractorCfg(
        write_image_to_file=False,
        save_step_frequency=1200,
        single_image=True,
    )


@configclass
class FactoryTaskPegInsertTactileDepthSingleCfg(FactoryTactileDepthSingleEnvCfg):
    task_name = "peg_insert"
    task = PegInsert()
    episode_length_s = 10.0


@configclass
class FactoryTaskGearMeshTactileDepthSingleCfg(FactoryTactileDepthSingleEnvCfg):
    task_name = "gear_mesh"
    task = GearMesh()
    episode_length_s = 20.0


@configclass
class FactoryTaskNutThreadTactileDepthSingleCfg(FactoryTactileDepthSingleEnvCfg):
    task_name = "nut_thread"
    task = NutThread()
    episode_length_s = 30.0


@configclass
class FactoryTaskPegInsertTactileDepthSinglePlayCfg(FactoryTaskPegInsertTactileDepthSingleCfg):
    """Without randomization; keeps the latency. Loads the newest extractor checkpoint of its log dir."""

    gsmini_right = _SENSOR_CFG.replace(prim_path=_RIGHT_SENSOR_PRIM_PATH, contact_sim_cfg=ContactSimulatorCfg())
    tactile_depth_feature_extractor = TactileRGBFeatureExtractorCfg(
        train=False,
        load_checkpoint=True,
        write_image_to_file=False,
        single_image=True,
    )
