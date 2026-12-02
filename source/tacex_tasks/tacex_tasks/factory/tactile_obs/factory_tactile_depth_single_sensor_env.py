"""Factory tasks whose policy observes the contact depth map or mask of the right GelSight Mini only."""

from __future__ import annotations

import torch

from tacex import GelSightSensor

from .factory_tactile_depth_env import FactoryTactileDepthEnv
from .factory_tactile_depth_single_sensor_env_cfg import FactoryTactileDepthSingleEnvCfg


class FactoryTactileDepthSingleEnv(FactoryTactileDepthEnv):
    """As :class:`FactoryTactileDepthEnv`, for a setup with only the right sensor.

    The left finger of the robot is unchanged physically, but it has no sensor.
    """

    cfg: FactoryTactileDepthSingleEnvCfg

    _extractor_dir_name = "depth_single"

    @property
    def _tactile_sensors(self) -> tuple:
        return (self.gsmini_right,)

    def _setup_tactile_sensors(self):
        self.gsmini_right = GelSightSensor(self.cfg.gsmini_right)
        self.scene.sensors["gsmini_right"] = self.gsmini_right

    def _step_feature_extractor(self, maps: torch.Tensor, labels: torch.Tensor):
        return self.feature_extractor.step(None, maps, labels)
