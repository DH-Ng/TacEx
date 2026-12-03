"""Factory tasks whose policy observes the contact depth map or mask of the right GelSight Mini only."""

from __future__ import annotations

from tacex import GelSightSensor

from .factory_tactile_depth_env import FactoryTactileDepthEnv
from .factory_tactile_depth_single_sensor_env_cfg import FactoryTactileDepthSingleEnvCfg


class FactoryTactileDepthSingleEnv(FactoryTactileDepthEnv):
    """As :class:`FactoryTactileDepthEnv`, for a setup with only the right sensor.

    The left finger of the robot is unchanged physically, but it has no sensor.
    """

    cfg: FactoryTactileDepthSingleEnvCfg

    _sensor_names = ("gsmini_right",)
    _extractor_dir_name = "feature_extractor_depth_single"

    def _setup_tactile_sensors(self):
        self.gsmini_right = GelSightSensor(self.cfg.gsmini_right)
        self.scene.sensors["gsmini_right"] = self.gsmini_right
