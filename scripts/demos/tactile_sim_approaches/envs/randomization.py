"""Domain randomization of the sensor outputs, enabled by the ``--randomize`` flag of the demos."""

from tacex import GelMarkerCfg, GelSightLatencyCfg, GelSightSensorCfg


def randomize_sensor_cfg(cfg: GelSightSensorCfg) -> GelSightSensorCfg:
    """Copy of the sensor cfg with image augmentation, latency and, if it has markers, marker augmentation."""
    cfg = cfg.copy()
    cfg.tactile_image_augmentation = GelSightSensorCfg.TactileImageAugmentationCfg(
        brightness=(-0.05, 0.05),
        contrast=(0.9, 1.1),
        saturation=(0.9, 1.1),
        channel_gain=(0.95, 1.05),
        shift_x_px=(-4.0, 4.0),
        shift_y_px=(-4.0, 4.0),
        rotation_deg=(-2.0, 2.0),
        noise_std=(0.0, 0.01),
    )
    if "marker_motion" in cfg.data_types:
        cfg.marker_cfg.augmentation = GelMarkerCfg.MarkerAugmentationCfg(
            position_noise_std_px=(0.0, 1.0),
            jitter_std_px=(0.0, 0.5),
            dropout_prob=(0.0, 0.02),
        )
    cfg.latency = GelSightLatencyCfg(lag_range=(0, 2))
    return cfg
