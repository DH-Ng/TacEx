# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""CNN regressing the keypoints of a grasped part (TCP frame) from tactile difference images."""

from __future__ import annotations

import torch
import torch.nn as nn

from .labels import NUM_KEYPOINTS, OBJECT_NAMES
from .preprocess import preprocess


def input_type_of(modality: str, sensors: tuple[str, ...]) -> str:
    """What a model looks at, e.g. ``"rgb:gsmini_left+gsmini_right"``."""
    return f"{modality}:{'+'.join(f'gsmini_{side}' for side in sensors)}"


class TactilePoseNet(nn.Module):
    """Keypoints and contact logit from difference images, conditioned on the object.

    Keeps a coarse spatial grid (and pixel coordinates as input channels), since the position of the contact is what has
    to be estimated. With several sensors, they share the CNN and their features are concatenated.

    Args:
        res: Input resolution (width, height).
        sensors: Sides the model looks at, "left" and/or "right".
        channels: Channels per sensor, 3 for tactile RGB images, 1 for contact depth maps or masks.
        modality: What the images show: "rgb", "depth" or "mask".
    """

    def __init__(
        self,
        res: tuple[int, int] = (64, 48),
        objects: tuple[str, ...] = OBJECT_NAMES,
        diff_scale: float = 4.0,
        sensors: tuple[str, ...] = ("right",),
        channels: int = 3,
        modality: str = "rgb",
    ):
        super().__init__()
        self.res = tuple(res)
        self.objects = tuple(objects)
        self.diff_scale = diff_scale
        self.sensors = tuple(sensors)
        self.channels = channels
        self.modality = modality

        layers, in_channels = [], channels + 2  # difference image + (x, y) coordinates
        for out_channels in (32, 64, 128, 128):
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, out_channels),
                nn.ReLU(),
            ]
            in_channels = out_channels
        self.cnn = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 4)))
        self.head = nn.Sequential(
            nn.Linear(in_channels * 3 * 4 * len(self.sensors) + len(self.objects), 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_KEYPOINTS * 3 + 1),
        )
        # normalization of the keypoint targets (mm), computed from the training data
        self.register_buffer("kp_mean", torch.zeros(NUM_KEYPOINTS * 3))
        self.register_buffer("kp_std", torch.ones(NUM_KEYPOINTS * 3))

    @property
    def input_type(self) -> str:
        return input_type_of(self.modality, self.sensors)

    def forward(self, diff: torch.Tensor, obj_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``diff`` (N * S, C, H, W) with the S sensors of a sample next to each other, ``obj_id`` (N,).

        Returns the normalized keypoints (N, 6) and the contact logits (N,).
        """
        n, _, h, w = diff.shape
        ys = torch.linspace(-1.0, 1.0, h, device=diff.device).view(1, 1, h, 1).expand(n, 1, h, w)
        xs = torch.linspace(-1.0, 1.0, w, device=diff.device).view(1, 1, 1, w).expand(n, 1, h, w)
        features = self.cnn(torch.cat((diff * self.diff_scale, xs, ys), dim=1))
        features = features.reshape(len(obj_id), -1)
        one_hot = nn.functional.one_hot(obj_id, len(self.objects)).to(features.dtype)
        out = self.head(torch.cat((features, one_hot), dim=1))
        return out[:, :-1], out[:, -1]

    def denormalize(self, kp_norm: torch.Tensor) -> torch.Tensor:
        return (kp_norm * self.kp_std + self.kp_mean).view(-1, NUM_KEYPOINTS, 3)

    def object_id(self, name: str) -> int:
        if name not in self.objects:
            raise ValueError(f"The model was not built for object '{name}', only for {self.objects}.")
        return self.objects.index(name)

    @torch.inference_mode()
    def predict(self, rgb: torch.Tensor, ref: torch.Tensor, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Tactile images + reference -> keypoints (N, 2, 3) in mm, contact probability (N,).

        The images are (N, H, W, 3), for a model with several sensors (N, S, H, W, 3) in the order of ``sensors``.
        """
        device = self.kp_mean.device
        if len(self.sensors) > 1:
            if rgb.ndim != 5 or rgb.shape[1] != len(self.sensors):
                raise ValueError(f"Expected images of the sensors {self.sensors}, got shape {tuple(rgb.shape)}.")
            rgb, ref = rgb.flatten(0, 1), ref.flatten(0, 1)
        diff = preprocess(rgb.to(device), ref.to(device), self.res)
        obj_id = torch.full((len(diff) // len(self.sensors),), self.object_id(name), dtype=torch.long, device=device)
        kp_norm, logit = self(diff, obj_id)
        return self.denormalize(kp_norm), torch.sigmoid(logit)


def save_checkpoint(model: TactilePoseNet, path, trained_objects: list[str], extra: dict | None = None):
    torch.save(
        {
            "cfg": {
                "res": list(model.res),
                "objects": list(model.objects),
                "diff_scale": model.diff_scale,
                "sensors": list(model.sensors),
                "channels": model.channels,
                "input_type": model.input_type,
            },
            "trained_objects": list(trained_objects),
            "state_dict": model.state_dict(),
            "extra": extra or {},
        },
        path,
    )


def load_model(path, device: str = "cpu", object_name: str | None = None) -> TactilePoseNet:
    """Loads a checkpoint in eval mode. ``object_name``: fail if the model has not been trained on it."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if object_name is not None and object_name not in checkpoint["trained_objects"]:
        raise ValueError(f"{path} was trained on {checkpoint['trained_objects']}, not on '{object_name}'.")
    cfg = checkpoint["cfg"]
    # older checkpoints only store the input type, or nothing (right sensor, RGB)
    modality, _, names = cfg.get("input_type", "rgb:gsmini_right").partition(":")
    sensors = tuple(cfg.get("sensors") or (name.removeprefix("gsmini_") for name in names.split("+")))
    channels = cfg.get("channels")
    if channels is None:
        channels = cfg.get("in_channels", 3)
        if channels != (3 if modality == "rgb" else 1) and len(sensors) > 1:
            raise ValueError(f"{path} stacks the sensors as channels, which is not supported anymore. Train it again.")
    model = TactilePoseNet(
        res=tuple(cfg["res"]),
        objects=tuple(cfg["objects"]),
        diff_scale=cfg["diff_scale"],
        sensors=sensors,
        channels=channels,
        modality=modality,
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()
