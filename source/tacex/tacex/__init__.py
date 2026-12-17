"""
Python module for simulating GelSight sensors inside Isaac Sim/Lab

The classes are imported on first access: task configs import modules of this package before Kit is running, and
importing the sensor loads ``pxr``, which then clashes with the USD libraries of Kit.
"""

import importlib
import sys

_EXPORTS = {
    "TacExRobot": ".articulation",
    "TacExRobotCfg": ".articulation",
    "TacExUipcRobot": ".articulation",
    "TacExUipcRobotCfg": ".articulation",
    "GelSightSensor": ".gelsight_sensor",
    "GelSightSensorCfg": ".gelsight_sensor_cfg",
    "GelSightLatencyCfg": ".gelsight_sensor_cfg",
    "GelMarkerCfg": ".gelsight_sensor_cfg",
    "GelSightSensorData": ".gelsight_sensor_data",
    "TactileOutput": ".tactile_output",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


# Register UI extensions. Only possible if Kit is already running. omni.ui and usdrt are not available in every app,
# e.g. when running headless without cameras.
if "carb" in sys.modules:
    try:
        from .ui_extension_example import UsdrtExamplePythonExtension
    except ModuleNotFoundError as e:
        if (e.name or "").split(".")[0] not in ("omni", "carb", "usdrt"):
            raise
    else:
        __all__.append("UsdrtExamplePythonExtension")
