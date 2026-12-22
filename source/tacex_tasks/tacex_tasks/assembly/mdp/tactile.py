# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Observations of the grasped part's keypoints, estimated from the GelSight Minis (see ``tacex.tactile_pose``)."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase

from tacex.latency import FrameDelayBuffer
from tacex.tactile_pose import dataset, labels
from tacex.tactile_pose.estimator import (
    FEATURE_DIM,
    TactileFeatureExtractor,
    add_keypoint_noise,
    difference_images,
    make_features,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg


def extractor_log_dir(env_cfg) -> str:
    """Where the extractor of an env saves and looks for its checkpoints."""
    name = f"feature_extractor_{env_cfg.tactile.modality}_{env_cfg.tactile.sensors}"
    return os.path.join(env_cfg.log_dir or os.path.join("logs", "tactile_pose"), name)


def _check_grasp_ranges(env_cfg, data_runs: dict[str, dict]) -> None:
    """Warn if parts can be grasped further off than in the data of the frozen estimator."""
    if env_cfg.events.reset_strategies is None:
        return
    object_name = env_cfg.tactile.object_name
    trained = dataset.trained_grasp_ranges(data_runs, object_name)
    if trained is None:
        print(f"[INFO - Feature Extractor]: The checkpoint does not record the grasp ranges for '{object_name}'.")
        return
    # read from the reset event, which also holds the defaults of the task
    params = env_cfg.events.reset_strategies.params["reset_term"].params["terms"]["reset_held_asset"].params
    ranges = (
        params["position_range"]["z"][1] * 1000,
        params["position_range"]["x"][1] * 1000,
        math.degrees(params["tilt_range"][1]),
    )
    if any(value > limit + 1e-3 for value, limit in zip(ranges, trained)):
        print(
            "[WARNING - Feature Extractor]: The grasp ranges (axial mm, lateral mm, tilt deg)"
            f" {tuple(round(v, 2) for v in ranges)} go beyond those the estimator was trained on, {trained}."
        )


def part_keypoints(env: ManagerBasedRLEnv) -> torch.Tensor:
    """True keypoints (N, 2, 3) of the grasped part in the TCP frame [mm]."""
    robot, held = env.scene["robot"].data, env.scene["held_asset"].data
    tcp = env.scene["robot"].body_names.index("TCP")
    points = labels.object_keypoints_world(env.cfg.tactile.object_name, held.root_pos_w.torch, held.root_quat_w.torch)
    return labels.to_fingertip_frame(points, robot.body_link_pos_w.torch[:, tcp], robot.body_link_quat_w.torch[:, tcp])


def true_keypoints(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Privileged observation (N, 6) of the true keypoints in the TCP frame [m]."""
    return part_keypoints(env).flatten(1) / 1000.0


class TactileKeypoints(ManagerTermBase):
    """Keypoints of the grasped part (TCP frame, m) and contact probability, (N, 7), see ``env.cfg.tactile``.

    The estimator is either frozen or trained on every step. Keypoint errors, training and latency advance once per env
    step, so the term has to be in exactly one observation group.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        tactile = env.cfg.tactile
        self.sensors = [env.scene[f"gsmini_{side}"] for side in tactile.sensor_sides]
        self.extractor = None
        if tactile.observation_source == "estimator":
            self.extractor = TactileFeatureExtractor(
                tactile.extractor,
                env.device,
                extractor_log_dir(env.cfg),
                tactile.object_name,
                tactile.modality,
                tactile.sensor_sides,
                tactile.resolution,
            )
            if not tactile.extractor.train:
                _check_grasp_ranges(env.cfg, self.extractor.data_runs)
        self.bias_mm = torch.zeros((env.num_envs, 1, 3), device=env.device)
        # delays the labels like the sensors delay their contact outputs
        latency = self.sensors[0].cfg.latency
        self.label_delay = None if latency is None else FrameDelayBuffer(env.num_envs, latency.lag_range, env.device)
        self._cache: tuple[int, torch.Tensor] | None = None
        self._visualizer = None
        if tactile.debug_vis:
            from tacex.tactile_pose.visualizer import KeypointVisualizer

            self._visualizer = KeypointVisualizer(offset=tactile.marker_offset)

    def reset(self, env_ids=None):
        all_ids = torch.arange(self.num_envs, device=self.device)
        # the env also passes slices
        env_ids = all_ids if env_ids is None else all_ids[env_ids]
        tactile = self._env.cfg.tactile
        noise = 2.0 * torch.rand_like(self.bias_mm[env_ids]) - 1.0
        self.bias_mm[env_ids] = noise * tactile.keypoint_bias_mm
        if self.label_delay is not None:
            self.label_delay.reset(env_ids)
            # one lag for all sensors and the labels
            lags = self.sensors[0].latency_lags
            for sensor in self.sensors[1:]:
                sensor.latency_lags[env_ids] = lags[env_ids]
            self.label_delay.lags[env_ids] = lags[env_ids].to(self.device)
        self._cache = None

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        if self._cache is not None and self._cache[0] == env.common_step_counter:
            return self._cache[1]
        features = self._compute(env)
        self._cache = (env.common_step_counter, features)
        return features

    def _compute(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tactile = env.cfg.tactile
        images = difference_images(self.sensors, tactile.modality, tactile.max_depth_mm).to(env.device)
        gt_mm = part_keypoints(env)
        depth = torch.stack([sensor.indentation_depth.to(env.device) for sensor in self.sensors])
        contact = depth.amax(0) > tactile.contact_depth_threshold_mm

        # labels of the time the images were captured
        label_mm, label_contact = gt_mm.clone(), contact.clone()
        if self.label_delay is not None:
            all_ids = torch.arange(env.num_envs, device=env.device)
            self.label_delay.apply({"keypoints": label_mm, "contact": label_contact}, all_ids)

        log = env.extras.setdefault("log", {}) if hasattr(env, "extras") else {}
        log["Tactile/contact_ratio"] = label_contact.float().mean()
        if self.extractor is None:
            pred_mm, prob = label_mm, label_contact.float()
        else:
            # estimate before training, so that the errors are those of images not trained on yet
            pred_mm, prob = self.extractor.predict(images)
            log["Tactile/contact_accuracy"] = ((prob > 0.5) == label_contact).float().mean()
            if label_contact.any():
                errors = labels.keypoint_errors(pred_mm[label_contact], label_mm[label_contact])
                log["Tactile/keypoint_error_mm"] = errors["dist_mm"].mean()
                log["Tactile/axis_error_deg"] = errors["angle_deg"].mean()
            if tactile.extractor.train:
                loss = self.extractor.train_step(images, label_mm, label_contact)
                if loss is not None:
                    log["Tactile/loss"] = loss

        if self._visualizer is not None:
            self._show(env, pred_mm, prob > tactile.contact_threshold, gt_mm, contact)
        features = make_features(pred_mm, prob, tactile.contact_threshold)
        assert features.shape[1] == FEATURE_DIM
        if tactile.keypoint_bias_mm > 0.0 or tactile.keypoint_noise_mm > 0.0:
            features = add_keypoint_noise(features, self.bias_mm, tactile.keypoint_noise_mm, tactile.contact_threshold)
        return features

    def _show(self, env, pred_mm, pred_visible, gt_mm, contact):
        robot = env.scene["robot"]
        tcp = robot.body_names.index("TCP")
        pos, quat = robot.data.body_link_pos_w.torch[:, tcp], robot.data.body_link_quat_w.torch[:, tcp]
        quat = math_utils.normalize(quat)
        self._visualizer.show("gt", gt_mm, pos, quat, mask=contact)
        self._visualizer.show("pred", pred_mm, pos, quat, mask=pred_visible)
