"""Factory tasks whose policy observes tactile contact depth maps or masks."""

from __future__ import annotations

import torch

from tacex.latency import FrameDelayBuffer

from .factory_tactile_depth_env_cfg import FactoryTactileDepthEnvCfg
from .factory_tactile_env import FactoryTactileEnv


class FactoryTactileDepthEnv(FactoryTactileEnv):
    """As :class:`FactoryTactileEnv`, with contact depth maps (or masks) instead of tactile RGB images.

    The maps are the sensors' contact outputs (see ``ContactSimulator``), which a real sensor can reproduce from a
    reconstructed surface. They are zero without contact, i.e. need no reference image. Their domain randomization and
    latency (sensor cfgs) only affect what the feature extractor sees. The extractor is trained against the labels of
    the time the maps were captured; the critic additionally gets the current keypoints.
    """

    cfg: FactoryTactileDepthEnvCfg

    # own directory per extractor
    _extractor_dir_name = "feature_extractor_depth"

    def __init__(self, cfg: FactoryTactileDepthEnvCfg, render_mode: str | None = None, **kwargs):
        if cfg.tactile_mode not in ("depth", "mask"):
            raise ValueError(f"tactile_mode must be 'depth' or 'mask', got '{cfg.tactile_mode}'.")
        super().__init__(cfg, render_mode, **kwargs)

        # delays the labels like the sensors delay their height maps
        latency = self._tactile_sensors[0].cfg.latency
        self.label_delay = None if latency is None else FrameDelayBuffer(self.num_envs, latency.lag_range, self.device)

    @property
    def _modality(self) -> str:
        return self.cfg.tactile_mode

    @property
    def _channels_per_sensor(self) -> int:
        return 1

    def _input_resolution(self) -> tuple[int, int]:
        return tuple(getattr(self.cfg, self._sensor_names[0]).sensor_camera_cfg.resolution)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self.label_delay is not None:
            self.label_delay.reset(env_ids)
            # one lag for all sensors and the labels
            first, *others = self._tactile_sensors
            lags = first.latency_lags
            ids = torch.as_tensor(env_ids, device=lags.device)
            for sensor in others:
                sensor.latency_lags[ids] = lags[ids]
            self.label_delay.lags[ids.to(self.device)] = lags[ids].to(self.device)

    def _tactile_inputs(self) -> torch.Tensor:
        """Contact maps (N, H, W, num_sensors) in [0, 1]."""
        # read each sensor once per observation: every read after a step is one frame of latency
        data_type = f"contact_{self.cfg.tactile_mode}"
        maps = torch.stack([sensor.data.output[data_type].to(self.device) for sensor in self._tactile_sensors], dim=-1)
        if self.cfg.tactile_mode == "depth":
            maps = (maps / self.cfg.max_depth_mm).clamp(max=1.0)
        # share of envs with a visible contact (0 means the policy gets no tactile signal)
        self.extras.setdefault("log", dict())["tactile_contact_ratio"] = (maps.amax((1, 2, 3)) > 0).float().mean()
        return maps

    def _extractor_labels(self, kp_mm: torch.Tensor, contact: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kp_mm, contact = kp_mm.clone(), contact.clone()
        if self.label_delay is not None:
            env_ids = torch.arange(self.num_envs, device=self.device)
            self.label_delay.apply({"keypoints": kp_mm, "contact": contact}, env_ids)
        return kp_mm, contact
