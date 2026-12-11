from __future__ import annotations

from isaaclab.utils import configclass

from tacex import GelSightSensorCfg

from .ball_roll_base_env_cfg import BallRollingEnvCfg
from .ball_roll_tacsl_env import BallRollingTacSLEnv
from .randomization import randomize_sensor_cfg
from .sensor_configs import TACSL_CFG, TAXIM_CFG, TAXIM_FOTS_CFG

SENSOR_CFGS = {"taxim": TAXIM_CFG, "fots": TAXIM_FOTS_CFG, "tacsl": TACSL_CFG}


@configclass
class BallRollingComparisonEnvCfg(BallRollingEnvCfg):
    approaches: list[str] = list(SENSOR_CFGS)
    """One robot per entry of :data:`SENSOR_CFGS`, placed next to each other in this order (towards +y)."""

    robot_spacing = 0.8
    """Distance between the robots (in meters)."""

    sensor_debug_vis = True
    randomize_sensors = False


class BallRollingComparisonEnv(BallRollingTacSLEnv):
    """Ball rolling with one robot per tactile simulation approach in the same env.

    All robots do the same motion. Based on the TacSL env, so every ball gets the SDF collision mesh TacSL needs and
    the physics is the same for all robots.
    """

    cfg: BallRollingComparisonEnvCfg

    def _add_to_scene_cfg(self, cfg: BallRollingComparisonEnvCfg):
        plate = cfg.scene.plate
        # replaced by one per robot
        cfg.scene.plate = None
        cfg.scene.ee_frame = None

        sensor_cfgs = {}
        for i, name in enumerate(cfg.approaches):
            y = (i - (len(cfg.approaches) - 1) / 2) * cfg.robot_spacing
            assets = {"robot": cfg.robot, "ball": cfg.ball, "plate": plate}
            for asset_name, asset_cfg in assets.items():
                asset_cfg = asset_cfg.copy()
                prim_name = "Robot" if asset_name == "robot" else asset_name
                asset_cfg.prim_path = f"{{ENV_REGEX_NS}}/{prim_name}_{name}"
                x, _, z = asset_cfg.init_state.pos
                asset_cfg.init_state.pos = (x, y, z)
                setattr(cfg.scene, f"{asset_name}_{name}", asset_cfg)
            sensor_cfgs[name] = self._sensor_cfg(name, cfg)
        # sensors last: the scene creates its entities in this order and the sensors need the assets
        for name, sensor_cfg in sensor_cfgs.items():
            setattr(cfg.scene, f"gsmini_{name}", sensor_cfg)

    def _scene_names(self) -> dict[str, tuple[str, str, str]]:
        return {name: (f"robot_{name}", f"ball_{name}", f"gsmini_{name}") for name in self.cfg.approaches}

    @staticmethod
    def _sensor_cfg(name: str, env_cfg: BallRollingComparisonEnvCfg) -> GelSightSensorCfg:
        """Sensor cfg of an approach, with all prim paths pointing to its own robot and ball."""
        cfg = SENSOR_CFGS[name].copy()
        robot = f"/World/envs/env_.*/Robot_{name}"
        ball = f"/World/envs/env_.*/ball_{name}"
        cfg.prim_path = f"{robot}/gelsight_mini_case"
        cfg.debug_vis = env_cfg.sensor_debug_vis
        if name == "fots":
            frames = cfg.marker_motion_sim_cfg.frame_transformer_cfg
            frames.prim_path = f"{robot}/gelsight_mini_gelpad"
            frames.target_frames[0].prim_path = ball
        elif name == "tacsl":
            sim_cfg = cfg.optical_sim_cfg.copy()
            sim_cfg.force_field.elastomer_prim_path_expr = f"{robot}/gelsight_mini_gelpad"
            sim_cfg.force_field.contact_object_prim_path_expr = ball
            # same cfg object -> one TacSL simulator for both outputs
            cfg.optical_sim_cfg = cfg.force_field_sim_cfg = sim_cfg
        return randomize_sensor_cfg(cfg) if env_cfg.randomize_sensors else cfg
