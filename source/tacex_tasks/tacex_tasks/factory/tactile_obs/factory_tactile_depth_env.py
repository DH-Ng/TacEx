"""Factory tasks whose policy observes tactile contact depth maps or masks."""

from __future__ import annotations

import os
import torch

from tacex.latency import FrameDelayBuffer

from .. import factory_utils
from .factory_tactile_depth_env_cfg import FactoryTactileDepthEnvCfg
from .factory_tactile_env import FactoryTactileEnv
from .feature_extractor_tactile_depth import TactileDepthFeatureExtractor


class FactoryTactileDepthEnv(FactoryTactileEnv):
    """As :class:`FactoryTactileEnv`, with contact depth maps (or masks) instead of tactile RGB images.

    The maps are the sensors' contact outputs (see ``ContactSimulator``), which a real sensor can reproduce from a
    reconstructed surface. Their domain randomization and latency (sensor cfgs) only affect what the feature
    extractor sees. The extractor is
    trained against the keypoints of the time the maps were captured; the critic additionally gets the current ones.
    """

    cfg: FactoryTactileDepthEnvCfg

    def __init__(self, cfg: FactoryTactileDepthEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        if self.cfg.tactile_mode not in ("depth", "mask"):
            raise ValueError(f"tactile_mode must be 'depth' or 'mask', got '{self.cfg.tactile_mode}'.")

        # delays the keypoint labels like the sensors delay their height maps
        latency = self._tactile_sensors[0].cfg.latency
        self.label_delay = None if latency is None else FrameDelayBuffer(self.num_envs, latency.lag_range, self.device)

    @property
    def _tactile_sensors(self) -> tuple:
        """Sensors the policy observes. The latency lags of the others follow the ones of the first."""
        return (self.gsmini_left, self.gsmini_right)

    # own directory per extractor: loading "the newest checkpoint" must not pick one of another network
    _extractor_dir_name = "depth"

    def _create_feature_extractor(self):
        if self.cfg.log_dir is not None:
            log_dir = f"{self.cfg.log_dir}/feature_extractor_{self._extractor_dir_name}"
        else:
            log_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "logs", self._extractor_dir_name)
        return TactileDepthFeatureExtractor(self.cfg.tactile_depth_feature_extractor, self.device, log_dir)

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

    def _compute_image_observations(self):
        # current ground truth keypoints of the held asset
        # ``out`` holds all keypoints: the returned copy with out-of-range ones set to -1 is not used, since its limits
        # (gelpad dimensions, along the world axes) reject most keypoints of the assets
        self.compute_keypoints(
            held_asset_pose=torch.cat((self.held_pos, self.held_quat), dim=1),
            asset_size=(
                self.cfg_task.held_asset_cfg.diameter,
                self.cfg_task.held_asset_cfg.diameter,
                self.cfg_task.held_asset_cfg.height,
            ),
            max_rel_pos=self._tactile_sensors[0].cfg.gelpad_dimensions.as_tuple,
            out=self.gt_keypoints,
        )
        # read each sensor once per observation: every read after a step is one frame of latency
        data_type = f"contact_{self.cfg.tactile_mode}"
        maps = torch.stack([sensor.data.output[data_type].to(self.device) for sensor in self._tactile_sensors], dim=-1)
        if self.cfg.tactile_mode == "depth":
            maps = (maps / self.cfg.max_depth_mm).clamp(max=1.0)

        labels = self.gt_keypoints.flatten(1).clone()
        if self.label_delay is not None:
            self.label_delay.apply({"keypoints": labels}, torch.arange(self.num_envs, device=self.device))

        pose_loss, embeddings = self._step_feature_extractor(maps, labels)
        self.feature_extractor_embeddings = embeddings.clone().detach()

        if "log" not in self.extras:
            self.extras["log"] = dict()
        if pose_loss is not None:
            self.extras["log"]["feature_ext_pose_loss"] = pose_loss
        # share of sensors which see a contact (0 means the policy gets no tactile signal)
        self.extras["log"]["tactile_contact_ratio"] = (maps.amax((1, 2)) > 0).float().mean()

        return self.feature_extractor_embeddings

    def _step_feature_extractor(self, maps: torch.Tensor, labels: torch.Tensor):
        """Feeds the maps (N, H, W, num_sensors) to the feature extractor."""
        return self.feature_extractor.step(maps[..., :1], maps[..., 1:], labels)

    def _get_observations(self):
        """Get actor/critic inputs using asymmetric critic."""
        embeddings = self._compute_image_observations()
        obs_dict, state_dict = self._get_factory_obs_state_dict()

        obs_dict["tactile_features"] = embeddings
        state_dict["tactile_features"] = embeddings
        state_dict["gt_keypoints"] = self.gt_keypoints.view(-1, 9)

        obs_tensors = factory_utils.collapse_obs_dict(obs_dict, self.cfg.obs_order + ["prev_actions"])
        state_tensors = factory_utils.collapse_obs_dict(state_dict, self.cfg.state_order + ["prev_actions"])
        return {"policy": obs_tensors, "critic": state_tensors}
