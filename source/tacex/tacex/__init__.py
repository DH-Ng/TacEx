"""
Python module for simulating GelSight sensors inside Isaac Sim/Lab
"""

from .articulation import TacExRobot, TacExRobotCfg, TacExUipcRobot, TacExUipcRobotCfg
from .gelsight_sensor import GelSightSensor
from .gelsight_sensor_cfg import GelSightLatencyCfg, GelSightSensorCfg
from .gelsight_sensor_data import GelSightSensorData

__all__ = ["TacExRobot", "TacExRobotCfg", "TacExUipcRobot", "TacExUipcRobotCfg", "GelSightSensor", "GelSightSensorCfg", "GelSightLatencyCfg", "GelSightSensorData"]

# Register UI extensions. omni.ui and usdrt are not available in every app, e.g. when running headless without cameras.
try:
    from .ui_extension_example import UsdrtExamplePythonExtension
except ModuleNotFoundError as e:
    if (e.name or "").split(".")[0] not in ("omni", "usdrt"):
        raise
else:
    __all__.append("UsdrtExamplePythonExtension")
