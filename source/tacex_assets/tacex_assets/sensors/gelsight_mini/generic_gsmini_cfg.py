from isaaclab.utils import configclass

from tacex import GelSightSensorCfg


@configclass
class GeneralGelSightMiniCfg(GelSightSensorCfg):
    """Typical values of the GelSight Mini: dimensions, sensor camera and indentation depth.

    No simulation approaches are defined here. Outputs are set with :attr:`GelSightSensorCfg.data_types`.
    """

    case_dimensions: GelSightSensorCfg.Dimensions = GelSightSensorCfg.Dimensions(
        width=32 / 1000, length=28 / 1000, height=24 / 1000
    )

    gelpad_dimensions: GelSightSensorCfg.Dimensions = GelSightSensorCfg.Dimensions(
        width=20.75 / 1000, length=25.25 / 1000, height=4 / 1000
    )

    max_indentation_depth: float = 0.0025
    """Matches the stop of the plate collider in the sensor assets."""

    sensor_camera_cfg: GelSightSensorCfg.SensorCameraCfg = GelSightSensorCfg.SensorCameraCfg(
        resolution=(320, 240),
        clipping_range_m=(0.024, 0.029),  # far plane behind the gel surface (24 mm + 4 mm gelpad)
    )

    update_period: float = 0.01
