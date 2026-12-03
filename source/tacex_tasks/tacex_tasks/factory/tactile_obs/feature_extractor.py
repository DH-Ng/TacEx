"""Estimation of the held object's keypoints from tactile images, frozen or trained during RL.

Network, inputs, labels and checkpoints match the tactile pose estimator of TacEx-Sim2Real, i.e. its checkpoints
(``scripts/tactile_pose/train.py``) can be used for the right RGB sensor.
"""

from __future__ import annotations

import glob
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from isaaclab.utils import configclass

from .keypoint_labels import NUM_KEYPOINTS, OBJECT_NAMES

FEATURE_DIM = NUM_KEYPOINTS * 3 + 1
"""Size of the observed features: keypoints (fingertip frame, m) and contact probability."""

DEFAULT_INPUT = "rgb:gsmini_right"
"""Input of checkpoints which do not store it (the ones of TacEx-Sim2Real)."""


class TactileKeypointNetwork(nn.Module):
    """Keypoints and contact logit from tactile difference images, conditioned on the object.

    Keeps a coarse spatial grid, since the position of the contact is what has to be estimated.
    """

    def __init__(
        self,
        res: tuple[int, int],
        in_channels: int = 3,
        objects: tuple[str, ...] = OBJECT_NAMES,
        diff_scale: float = 4.0,
    ):
        super().__init__()
        self.res = tuple(res)
        """Input resolution (width, height)."""
        self.in_channels = in_channels
        self.objects = tuple(objects)
        self.diff_scale = diff_scale

        layers, channels = [], in_channels + 2  # images + (x, y) coordinates
        for out_channels in (32, 64, 128, 128):
            layers += [
                nn.Conv2d(channels, out_channels, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, out_channels),
                nn.ReLU(),
            ]
            channels = out_channels
        self.cnn = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 4)))
        self.head = nn.Sequential(
            nn.Linear(channels * 3 * 4 + len(self.objects), 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_KEYPOINTS * 3 + 1),
        )
        # normalization of the keypoint targets (mm)
        self.register_buffer("kp_mean", torch.zeros(NUM_KEYPOINTS * 3))
        self.register_buffer("kp_std", torch.ones(NUM_KEYPOINTS * 3))

    def forward(self, diff: torch.Tensor, obj_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``diff`` (N, C, H, W), ``obj_id`` (N,) -> normalized keypoints (N, 6), contact logits (N,)."""
        n, _, h, w = diff.shape
        ys = torch.linspace(-1.0, 1.0, h, device=diff.device).view(1, 1, h, 1).expand(n, 1, h, w)
        xs = torch.linspace(-1.0, 1.0, w, device=diff.device).view(1, 1, 1, w).expand(n, 1, h, w)
        features = self.cnn(torch.cat((diff * self.diff_scale, xs, ys), dim=1)).flatten(1)
        one_hot = F.one_hot(obj_id, len(self.objects)).to(features.dtype)
        out = self.head(torch.cat((features, one_hot), dim=1))
        return out[:, :-1], out[:, -1]


@configclass
class TactileFeatureExtractorCfg:
    """Two modes: frozen (``train=False``, needs a checkpoint) and trained during RL (``train=True``)."""

    train: bool = True
    """Train on every observation. Starts from the checkpoint if one is loaded, otherwise from scratch."""

    load_checkpoint: bool = False
    """Load ``checkpoint_path``, or the newest checkpoint of the log directory if the path is empty."""

    checkpoint_path: str = ""

    learning_rate: float = 1e-4

    empty_prob: float = 0.08
    """Share of training samples replaced by no-contact ones, which hardly occur while an object is grasped."""

    save_step_frequency: int = 1200
    """Observations between two checkpoints (only if trained)."""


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


def checkpoint_resolution(path: str) -> tuple[int, int]:
    """Input resolution (width, height) of the model in a checkpoint."""
    return tuple(torch.load(path, map_location="cpu", weights_only=True)["cfg"]["res"])


class TactileFeatureExtractor:
    """Applies, and optionally trains, :class:`TactileKeypointNetwork`.

    Args:
        object_name: Held object, one of :data:`OBJECT_NAMES`.
        input_type: What the images show, e.g. "rgb:gsmini_right". Checkpoints of another input are rejected.
        in_channels: Channels of the images of all sensors together.
        res: Input resolution (width, height) of a new model.
    """

    def __init__(
        self,
        cfg: TactileFeatureExtractorCfg,
        device: str,
        log_dir: str,
        object_name: str,
        input_type: str,
        in_channels: int,
        res: tuple[int, int],
    ):
        self.cfg = cfg
        self.device = device
        self.log_dir = log_dir
        self.object_name = object_name
        self.input_type = input_type
        self.step_count = 0
        self.trained_objects: set[str] = set()
        self._has_normalization = False

        path = find_checkpoint(cfg, log_dir)
        if path is not None:
            self._load(path, in_channels)
        else:
            print("[INFO - Feature Extractor]: Training from scratch.")
            self.model = TactileKeypointNetwork(res, in_channels).to(device)
        self.object_id = self.model.objects.index(object_name)

        if cfg.train:
            os.makedirs(log_dir, exist_ok=True)
            self.model.train()
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.learning_rate)
        else:
            self.model.eval().requires_grad_(False)

    def _load(self, path: str, in_channels: int):
        print(f"[INFO - Feature Extractor]: Loading checkpoint {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        cfg = checkpoint["cfg"]
        input_type = cfg.get("input_type", DEFAULT_INPUT)
        if input_type != self.input_type:
            raise ValueError(f"{path} was trained on '{input_type}', this env provides '{self.input_type}'.")
        self.trained_objects = set(checkpoint["trained_objects"])
        # fine-tuning on a new object is fine
        if not self.cfg.train and self.object_name not in self.trained_objects:
            raise ValueError(f"{path} was trained on {sorted(self.trained_objects)}, not on '{self.object_name}'.")
        self.model = TactileKeypointNetwork(
            tuple(cfg["res"]), cfg.get("in_channels", 3), tuple(cfg["objects"]), cfg["diff_scale"]
        )
        if self.model.in_channels != in_channels:
            raise ValueError(f"{path} expects {self.model.in_channels} channels, this env provides {in_channels}.")
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self._has_normalization = True

    def save(self, path: str):
        model = self.model
        torch.save(
            {
                "cfg": {
                    "res": list(model.res),
                    "objects": list(model.objects),
                    "diff_scale": model.diff_scale,
                    "in_channels": model.in_channels,
                    "input_type": self.input_type,
                },
                "trained_objects": sorted(self.trained_objects | {self.object_name}),
                "state_dict": model.state_dict(),
                "extra": {"step": self.step_count},
            },
            path,
        )

    def _resize(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device).float().permute(0, 3, 1, 2)
        size = (self.model.res[1], self.model.res[0])
        if tuple(images.shape[-2:]) == size:
            return images
        return F.interpolate(images, size=size, mode="bilinear", align_corners=False, antialias=True)

    def _object_ids(self, num: int) -> torch.Tensor:
        return torch.full((num,), self.object_id, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Difference images (N, H, W, C) -> keypoints (N, 2, 3) in mm, contact probability (N,)."""
        diff = self._resize(images)
        kp_norm, logit = self.model(diff, self._object_ids(len(diff)))
        kp_mm = (kp_norm * self.model.kp_std + self.model.kp_mean).view(-1, NUM_KEYPOINTS, 3)
        return kp_mm, torch.sigmoid(logit)

    def train_step(self, images: torch.Tensor, kp_mm: torch.Tensor, contact: torch.Tensor) -> torch.Tensor | None:
        """One optimizer step. Returns the loss, None as long as no contact has been seen by a new model."""
        # RL libraries step the env in inference mode, whose tensors cannot be used by autograd: clone them
        with torch.inference_mode(False), torch.enable_grad():
            diff = self._resize(images.clone())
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

            empty = torch.rand(len(diff), device=diff.device) < self.cfg.empty_prob
            diff = diff * ~empty[:, None, None, None]
            contact = contact & ~empty

            kp_norm, logit = self.model(diff, self._object_ids(len(diff)))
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
