# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Estimation of the keypoints during RL, with a frozen model or one trained on the rollouts, and the observed
features.
"""

from __future__ import annotations

import glob
import os

import torch
import torch.nn.functional as F

from isaaclab.utils.configclass import configclass

from .labels import NUM_KEYPOINTS
from .model import TactilePoseNet, input_type_of, load_model, save_checkpoint
from .preprocess import resize

FEATURE_DIM = NUM_KEYPOINTS * 3 + 1
"""Size of the observed features: keypoints (TCP frame, m) and contact probability."""


@configclass
class TactileFeatureExtractorCfg:
    """Two modes: frozen (``train=False``, needs a checkpoint) and trained during RL (``train=True``)."""

    train: bool = True
    """Train on every observation. Starts from the checkpoint if one is loaded, otherwise from scratch."""

    load_checkpoint: bool = False
    """Load :attr:`checkpoint_path`, or the newest checkpoint of the log directory if the path is empty."""

    checkpoint_path: str = ""

    learning_rate: float = 1e-4

    empty_prob: float = 0.08
    """Share of training samples replaced by no-contact ones, which hardly occur while a part is grasped."""

    save_step_frequency: int = 1200
    """Training steps between two checkpoints."""


def find_checkpoint(cfg: TactileFeatureExtractorCfg, log_dir: str) -> str | None:
    """Path of the checkpoint to load, None to start from scratch. Raises if a frozen model has no checkpoint."""
    path = None
    if cfg.load_checkpoint:
        if cfg.checkpoint_path:
            if not os.path.isfile(cfg.checkpoint_path):
                raise FileNotFoundError(f"No feature extractor checkpoint at '{cfg.checkpoint_path}'.")
            return cfg.checkpoint_path
        path = max(glob.glob(os.path.join(log_dir, "estimator_step_*.pt")), key=os.path.getmtime, default=None)
    if path is None and not cfg.train:
        raise ValueError(
            "A frozen feature extractor needs a checkpoint: set `load_checkpoint=True` and `checkpoint_path`"
            f" (no checkpoint to load from '{log_dir}')."
        )
    return path


class TactileFeatureExtractor:
    """Applies, and optionally trains, :class:`~.model.TactilePoseNet`.

    Images are difference images (N, S, H, W, C) of the S sensors.

    Args:
        object_name: Grasped part, see :data:`~.labels.OBJECTS`.
        modality: "rgb", "depth" or "mask". Checkpoints of another input are rejected.
        sensors: Sides the images come from.
        res: Input resolution (width, height) of a new model.
    """

    def __init__(
        self,
        cfg: TactileFeatureExtractorCfg,
        device: str,
        log_dir: str,
        object_name: str,
        modality: str,
        sensors: tuple[str, ...],
        res: tuple[int, int],
    ):
        self.cfg = cfg
        self.device = device
        self.log_dir = log_dir
        self.object_name = object_name
        self.step_count = 0
        self.trained_objects: set[str] = set()
        self._has_normalization = False

        self.data_runs: dict[str, dict] = {}
        """Data the loaded model has been trained on, see :func:`~.dataset.load_shards`. Empty if unknown."""
        path = find_checkpoint(cfg, log_dir)
        if path is None:
            print("[INFO - Feature Extractor]: Training from scratch.")
            self.model = TactilePoseNet(
                res, sensors=sensors, channels=3 if modality == "rgb" else 1, modality=modality
            ).to(device)
        else:
            print(f"[INFO - Feature Extractor]: Loading checkpoint {path}")
            self.model = load_model(path, device)
            expected = input_type_of(modality, sensors)
            if self.model.input_type != expected:
                raise ValueError(f"{path} was trained on '{self.model.input_type}', this env provides '{expected}'.")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            self.trained_objects = set(checkpoint["trained_objects"])
            self.data_runs = checkpoint["extra"].get("data", {})
            # fine-tuning on a new part is fine
            if not cfg.train and object_name not in self.trained_objects:
                raise ValueError(f"{path} was trained on {sorted(self.trained_objects)}, not on '{object_name}'.")
            self._has_normalization = True
        self.object_id = self.model.object_id(object_name)

        if cfg.train:
            self.model.train()
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate)
        else:
            self.model.eval().requires_grad_(False)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        extra = {"step": self.step_count, "data": self.data_runs}
        save_checkpoint(self.model, path, sorted(self.trained_objects | {self.object_name}), extra)

    def _prepare(self, images: torch.Tensor) -> torch.Tensor:
        """(N, S, H, W, C) -> (N * S, C, height, width) at the resolution of the model."""
        return resize(images.to(self.device).float().flatten(0, 1).permute(0, 3, 1, 2), self.model.res)

    def _object_ids(self, num: int) -> torch.Tensor:
        return torch.full((num,), self.object_id, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Difference images -> keypoints (N, 2, 3) in mm, contact probability (N,)."""
        kp_norm, logit = self.model(self._prepare(images), self._object_ids(len(images)))
        return self.model.denormalize(kp_norm), torch.sigmoid(logit)

    def train_step(self, images: torch.Tensor, kp_mm: torch.Tensor, contact: torch.Tensor) -> torch.Tensor | None:
        """One optimizer step. Returns the loss, None as long as a new model has not seen any contact."""
        # RL libraries step the env in inference mode, whose tensors cannot be used by autograd: clone them
        with torch.inference_mode(False), torch.enable_grad():
            diff = self._prepare(images.clone())
            target = kp_mm.clone().flatten(1)
            contact = contact.clone()

            if not self._has_normalization:
                if not contact.any():
                    return None
                seen = target[contact]
                self.model.kp_mean.copy_(seen.mean(0))
                # lower bound: some coordinates hardly vary
                self.model.kp_std.copy_(seen.std(0, unbiased=False).clamp(min=2.0))
                self._has_normalization = True

            empty = torch.rand(len(contact), device=diff.device) < self.cfg.empty_prob
            diff = diff * ~empty.repeat_interleave(len(self.model.sensors))[:, None, None, None]
            contact = contact & ~empty

            kp_norm, logit = self.model(diff, self._object_ids(len(contact)))
            target = (target - self.model.kp_mean) / self.model.kp_std
            kp_loss = F.smooth_l1_loss(kp_norm, target, reduction="none", beta=0.2).mean(1)
            kp_loss = (kp_loss * contact).sum() / contact.sum().clamp(min=1)
            loss = kp_loss + 0.1 * F.binary_cross_entropy_with_logits(logit, contact.float())
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            self.step_count += 1
            if self.step_count % self.cfg.save_step_frequency == 0:
                self.save(os.path.join(self.log_dir, f"estimator_step_{self.step_count}.pt"))
            return loss.detach()


def make_features(kp_mm: torch.Tensor, contact_prob: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Observed features (N, 7): keypoints (m, zero without contact) and contact probability."""
    visible = contact_prob > threshold
    return torch.cat(((kp_mm * visible[:, None, None]).flatten(1) / 1000.0, contact_prob[:, None]), dim=-1)


def add_keypoint_noise(
    features: torch.Tensor,
    bias_mm: torch.Tensor,
    noise_std_mm: float,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Adds errors to the keypoints of the features, which stay zero without contact. Only for simulation.

    Args:
        bias_mm: Constant error (N, 1, 3), e.g. drawn once per episode.
        noise_std_mm: Standard deviation of the noise drawn in every call.
    """
    keypoints = features[:, :-1].view(-1, NUM_KEYPOINTS, 3)
    noise = bias_mm + torch.randn_like(keypoints) * noise_std_mm
    noise = noise * (features[:, -1] > threshold)[:, None, None]
    return torch.cat(((keypoints + noise / 1000.0).flatten(1), features[:, -1:]), dim=-1)


def quantize(img: torch.Tensor) -> torch.Tensor:
    """Float images in [0, 1] with the values of 8 bit images, like the ones of cameras and of recorded datasets."""
    return (img.clamp(0.0, 1.0) * 255.0).round() / 255.0


def reference_images(sensor) -> torch.Tensor:
    """No-contact images (1 or N, H, W, 3) of a simulated or real GelSight sensor."""
    reference = sensor.data.output.get("reference_rgb")
    if reference is not None:  # real sensor
        return reference
    pool, index = sensor.optical_simulator.no_contact_images()
    return pool[index.to(pool.device)]


def difference_images(sensors: list, modality: str, max_depth_mm: float = 2.5) -> torch.Tensor:
    """Input (N, S, H, W, C) of the extractor from S simulated or real sensors. Reads each sensor once.

    "rgb": tactile image minus the no-contact one. "depth"/"mask": the contact outputs, which are zero without contact.
    """
    images = []
    for sensor in sensors:
        if modality == "rgb":
            rgb = sensor.data.output["tactile_rgb"]
            images.append(quantize(rgb) - quantize(reference_images(sensor).to(rgb.device)))
        else:
            contact = sensor.data.output[f"contact_{modality}"]
            if modality == "depth":
                contact = (contact / max_depth_mm).clamp(max=1.0)
            images.append(contact.float().reshape(*contact.shape[:3], 1))
    return torch.stack(images, dim=1)
