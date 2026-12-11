"""
Python module for simulating GelSight sensors inside Isaac Sim/Lab
"""

from .articulation import TacExRobot, TacExRobotCfg, TacExUipcRobot, TacExUipcRobotCfg
from .gelsight_sensor import GelSightSensor
from .gelsight_sensor_cfg import GelMarkerCfg, GelSightLatencyCfg, GelSightSensorCfg
from .gelsight_sensor_data import GelSightSensorData
from .tactile_output import TactileOutput

__all__ = [
    "TacExRobot",
    "TacExRobotCfg",
    "TacExUipcRobot",
    "TacExUipcRobotCfg",
    "GelSightSensor",
    "GelSightSensorCfg",
    "GelSightLatencyCfg",
    "GelMarkerCfg",
    "GelSightSensorData",
    "TactileOutput",
]

# Register UI extensions. omni.ui and usdrt are not available in every app, e.g. when running headless without cameras.
try:
    from .ui_extension_example import UsdrtExamplePythonExtension
except ModuleNotFoundError as e:
    if (e.name or "").split(".")[0] not in ("omni", "usdrt"):
        raise
else:
    __all__.append("UsdrtExamplePythonExtension")
