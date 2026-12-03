# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
import os
import torch

import isaacsim.core.utils.torch as torch_utils

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim.schemas import modify_rigid_body_properties
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.sim.spawners.materials import spawn_rigid_body_material
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from tacex import GelSightSensor

from .. import factory_utils
from ..factory_ik_joint_control_env import FactoryIKJointControlEnv
from . import keypoint_labels as labels
from .factory_tactile_env_cfg import FactoryTactileEnvCfg
from .feature_extractor import TactileFeatureExtractor, checkpoint_resolution, find_checkpoint
from .keypoint_labels import NUM_KEYPOINTS
from .keypoint_visualizer import KeypointVisualizer

OBJECT_OF_TASK = {"peg_insert": "peg", "gear_mesh": "gear", "nut_thread": "nut"}


def _quantize(img: torch.Tensor) -> torch.Tensor:
    """Float images in [0, 1] with the values of 8 bit images, like the ones of cameras and of recorded datasets."""
    return (img.clamp(0.0, 1.0) * 255.0).round() / 255.0


class FactoryTactileEnv(FactoryIKJointControlEnv):
    """Factory tasks whose policy observes the held object's keypoints, estimated from the GelSight Minis.

    Two keypoints on the object's axis (top and bottom end) are estimated in the fingertip frame from the difference
    of the tactile images to the ones without contact. The estimator is either frozen or trained during RL, see
    :class:`TactileFeatureExtractorCfg`. The critic additionally observes the true keypoints.

    Uses the IK control defined in FactoryIKJointControlEnv.
    """

    cfg: FactoryTactileEnvCfg

    _sensor_names: tuple[str, ...] = ("gsmini_left", "gsmini_right")
    """Sensors the policy observes."""

    _extractor_dir_name = "feature_extractor"

    def __init__(self, cfg: FactoryTactileEnvCfg, render_mode: str | None = None, **kwargs):
        if cfg.observation_source not in ("estimator", "ground_truth"):
            raise ValueError(
                f"observation_source must be 'estimator' or 'ground_truth', got '{cfg.observation_source}'."
            )
        self.object_name = OBJECT_OF_TASK[cfg.task_name]
        self._keypoint_visualizer = None
        self._match_sensors_to_checkpoint(cfg)

        super().__init__(cfg, render_mode, **kwargs)

        self.feature_extractor = self._create_feature_extractor()
        self.gt_keypoints_mm = torch.zeros((self.num_envs, NUM_KEYPOINTS, 3), device=self.device)
        self._keypoint_bias_mm = torch.zeros((self.num_envs, 1, 3), device=self.device)
        # last estimate and contacts, for the debug visualization
        self._pred_keypoints_mm = None
        self._pred_visible = None
        self._gt_contact = None

    @property
    def _tactile_sensors(self) -> list:
        return [getattr(self, name) for name in self._sensor_names]

    @property
    def _modality(self) -> str:
        return "rgb"

    @property
    def _channels_per_sensor(self) -> int:
        return 3

    def _extractor_log_dir(self, cfg) -> str:
        if cfg.log_dir is not None:
            return os.path.join(cfg.log_dir, self._extractor_dir_name)
        return os.path.join(os.path.dirname(os.path.realpath(__file__)), "logs", self._extractor_dir_name)

    def _match_sensors_to_checkpoint(self, cfg):
        """The sensors have to produce images like the ones the estimator was trained on."""
        if cfg.observation_source == "ground_truth" or not cfg.tactile_feature_extractor.load_checkpoint:
            return
        path = find_checkpoint(cfg.tactile_feature_extractor, self._extractor_log_dir(cfg))
        if path is None:
            return
        res = checkpoint_resolution(path)
        for name in self._sensor_names:
            sensor_cfg = getattr(cfg, name)
            # real sensors have no simulated camera, their images are resized by the extractor
            if getattr(sensor_cfg, "sensor_camera_cfg", None) is not None:
                sensor_cfg.sensor_camera_cfg.resolution = res
                if sensor_cfg.optical_sim_cfg is not None:
                    sensor_cfg.optical_sim_cfg.tactile_img_res = res

    def _input_resolution(self) -> tuple[int, int]:
        """Resolution (width, height) of the images of a new extractor."""
        return tuple(getattr(self.cfg, self._sensor_names[0]).optical_sim_cfg.tactile_img_res)

    def _create_feature_extractor(self):
        if self.cfg.observation_source == "ground_truth":
            return None
        return TactileFeatureExtractor(
            self.cfg.tactile_feature_extractor,
            self.device,
            self._extractor_log_dir(self.cfg),
            self.object_name,
            input_type=f"{self._modality}:{'+'.join(self._sensor_names)}",
            in_channels=self._channels_per_sensor * len(self._sensor_names),
            res=self._input_resolution(),
        )

    def _setup_scene(self):
        """Initialize simulation scene."""
        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(),
            translation=(0.0, 0.0, -1.05),
        )

        # spawn a usd file of a table into the scene
        cfg = sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd")
        cfg.func(
            "/World/envs/env_.*/Table",
            cfg,
            translation=(0.55, 0.0, 0.0),
            orientation=(0.70711, 0.0, 0.0, 0.70711),
        )

        self._robot = self.cfg.robot.class_type(self.cfg.robot)

        # Modify gelpad physics
        gelpad_left_rigid_body_path = "/World/envs/env_0/Robot/gsmini_gelpad_left"
        gelpad_right_rigid_body_path = "/World/envs/env_0/Robot/gsmini_gelpad_right"
        modify_rigid_body_properties(
            prim_path=gelpad_left_rigid_body_path,
            cfg=self.cfg.gelpad_rigidbody_properties,
        )

        modify_rigid_body_properties(
            prim_path=gelpad_right_rigid_body_path,
            cfg=self.cfg.gelpad_rigidbody_properties,
        )
        # change physics material
        material_cfg = sim_utils.RigidBodyMaterialCfg(
            static_friction=0.9,
            dynamic_friction=0.7,
            restitution=0.0,
            compliant_contact_stiffness=10.0,
            compliant_contact_damping=5.0,
        )
        spawn_rigid_body_material(
            prim_path="/World/gelpad_material",
            cfg=material_cfg,
        )

        sim_utils.bind_physics_material(
            prim_path=gelpad_left_rigid_body_path,
            material_path="/World/gelpad_material",
        )

        sim_utils.bind_physics_material(
            prim_path=gelpad_right_rigid_body_path,
            material_path="/World/gelpad_material",
        )

        self._fixed_asset = Articulation(self.cfg_task.fixed_asset)
        self._held_asset = Articulation(self.cfg_task.held_asset)
        if self.cfg_task.name == "gear_mesh":
            self._small_gear_asset = Articulation(self.cfg_task.small_gear_cfg)
            self._large_gear_asset = Articulation(self.cfg_task.large_gear_cfg)

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            # we need to explicitly filter collisions for CPU simulation
            self.scene.filter_collisions()

        self.scene.articulations["robot"] = self._robot
        self.scene.articulations["fixed_asset"] = self._fixed_asset
        self.scene.articulations["held_asset"] = self._held_asset
        if self.cfg_task.name == "gear_mesh":
            self.scene.articulations["small_gear"] = self._small_gear_asset
            self.scene.articulations["large_gear"] = self._large_gear_asset

        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        self._setup_tactile_sensors()

    def _setup_tactile_sensors(self):
        # GelSight Mini's
        self.gsmini_left = GelSightSensor(self.cfg.gsmini_left)
        self.scene.sensors["gsmini_left"] = self.gsmini_left

        self.gsmini_right = GelSightSensor(self.cfg.gsmini_right)
        self.scene.sensors["gsmini_right"] = self.gsmini_right

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self.cfg.keypoint_bias_mm > 0.0:
            noise = 2.0 * torch.rand((len(env_ids), 1, 3), device=self.device) - 1.0
            self._keypoint_bias_mm[env_ids] = noise * self.cfg.keypoint_bias_mm

    def get_handheld_asset_relative_pose(self):
        """Adds a random in-hand offset and tilt to the default grasp, see ``cfg.grasp_ranges``."""
        pos, quat = super().get_handheld_asset_relative_pose()
        if self.cfg.grasp_ranges is None:
            return pos, quat

        asset_quat, asset_pos = torch_utils.tf_inverse(quat, pos)  # asset in the (flipped) fingertip frame
        axial, lateral, tilt = self.cfg.grasp_ranges
        noise = 2.0 * torch.rand((self.num_envs, 3), device=self.device) - 1.0
        offset = torch.zeros((self.num_envs, 3), device=self.device)
        offset[:, 0] = noise[:, 0] * lateral / 1000.0  # in the gel plane
        offset[:, 2] = noise[:, 1] * axial / 1000.0  # along the finger
        # tilt in the gel plane, i.e. around the closing direction of the gripper (y)
        y_axis = torch.tensor([0.0, 1.0, 0.0], device=self.device).repeat(self.num_envs, 1)
        tilt_quat = torch_utils.quat_from_angle_axis(noise[:, 2] * math.radians(tilt), y_axis)

        asset_quat, asset_pos = torch_utils.tf_combine(tilt_quat, offset, asset_quat, asset_pos)
        quat, pos = torch_utils.tf_inverse(asset_quat, asset_pos)
        return pos, quat

    def _tactile_inputs(self) -> torch.Tensor:
        """Difference images (N, H, W, 3 * num_sensors) to the undeformed gels."""
        images = []
        for sensor in self._tactile_sensors:
            output = sensor.data.output
            rgb = output["tactile_rgb"]
            if output.get("reference_rgb") is not None:  # real sensor
                reference = output["reference_rgb"]
            else:
                pool, index = sensor.optical_simulator.no_contact_images()
                reference = pool[index.to(pool.device)]
            images.append(_quantize(rgb.to(self.device)) - _quantize(reference.to(self.device)))
        return torch.cat(images, dim=-1)

    def _keypoint_labels(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Current keypoints (N, 2, 3) in the fingertip frame (mm) and contact flags (N,). Call after reading the
        sensors."""
        keypoints = labels.object_keypoints_world(self.object_name, self.held_pos, self.held_quat)
        kp_mm = labels.to_fingertip_frame(keypoints, self.fingertip_midpoint_pos, self.fingertip_midpoint_quat)
        depth = torch.stack([sensor.indentation_depth.to(self.device) for sensor in self._tactile_sensors])
        return kp_mm, depth.amax(0) > self.cfg.contact_depth_threshold_mm

    def _extractor_labels(self, kp_mm: torch.Tensor, contact: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Labels belonging to the images of :meth:`_tactile_inputs`."""
        return kp_mm, contact

    def _make_features(self, kp_mm: torch.Tensor, contact_prob: torch.Tensor) -> torch.Tensor:
        """Observed features: keypoints (m, zero without contact) and contact probability."""
        visible = contact_prob > self.cfg.contact_threshold
        self._pred_keypoints_mm, self._pred_visible = kp_mm, visible
        return torch.cat(((kp_mm * visible[:, None, None]).flatten(1) / 1000.0, contact_prob[:, None]), dim=-1)

    def _add_keypoint_noise(self, features: torch.Tensor) -> torch.Tensor:
        """Adds the keypoint errors of the cfg to the features. Only called in simulation: :meth:`_make_features` is
        also used with real sensors, whose estimates must not be disturbed further."""
        if self.cfg.keypoint_bias_mm <= 0.0 and self.cfg.keypoint_noise_mm <= 0.0:
            return features
        keypoints = features[:, :-1].view(-1, NUM_KEYPOINTS, 3)
        noise_mm = self._keypoint_bias_mm
        if self.cfg.keypoint_noise_mm > 0.0:
            noise_mm = noise_mm + torch.randn_like(keypoints) * self.cfg.keypoint_noise_mm
        # the keypoints stay zero without contact
        noise_mm = noise_mm * self._pred_visible[:, None, None]
        return torch.cat(((keypoints + noise_mm / 1000.0).flatten(1), features[:, -1:]), dim=-1)

    def _compute_image_observations(self) -> torch.Tensor:
        images = self._tactile_inputs()
        self.gt_keypoints_mm, self._gt_contact = self._keypoint_labels()
        label_mm, label_contact = self._extractor_labels(self.gt_keypoints_mm, self._gt_contact)

        if self.cfg.observation_source == "ground_truth":
            return self._add_keypoint_noise(self._make_features(label_mm, label_contact.float()))

        # estimate before training, so that the logged errors are the ones of images not trained on yet
        pred_mm, contact_prob = self.feature_extractor.predict(images)
        log = self.extras.setdefault("log", dict())
        if self.cfg.tactile_feature_extractor.train:
            loss = self.feature_extractor.train_step(images, label_mm, label_contact)
            if loss is not None:
                log["tactile_pose/loss"] = loss
        self._log_estimator_errors(pred_mm, contact_prob, label_mm, label_contact)
        return self._add_keypoint_noise(self._make_features(pred_mm, contact_prob))

    def _log_estimator_errors(self, pred_mm, contact_prob, gt_mm, contact):
        log = self.extras.setdefault("log", dict())
        log["tactile_pose/contact_accuracy"] = ((contact_prob > 0.5) == contact).float().mean()
        log["tactile_pose/contact_ratio"] = contact.float().mean()
        if contact.any():
            errors = labels.keypoint_errors(pred_mm[contact], gt_mm[contact])
            log["tactile_pose/keypoint_error_mm"] = errors["dist_mm"].mean()
            log["tactile_pose/axis_error_deg"] = errors["angle_deg"].mean()

    def _get_observations(self):
        """Get actor/critic inputs using asymmetric critic."""
        features = self._compute_image_observations()
        obs_dict, state_dict = self._get_factory_obs_state_dict()

        obs_dict["tactile_keypoints"] = features
        state_dict["tactile_keypoints"] = features
        state_dict["gt_keypoints"] = self.gt_keypoints_mm.flatten(1) / 1000.0

        obs_tensors = factory_utils.collapse_obs_dict(obs_dict, self.cfg.obs_order + ["prev_actions"])
        state_tensors = factory_utils.collapse_obs_dict(state_dict, self.cfg.state_order + ["prev_actions"])
        return {"policy": obs_tensors, "critic": state_tensors}

    def _get_factory_rew_dict(self, curr_successes):
        """Compute reward terms at current timestep."""
        rew_dict, rew_scales = {}, {}

        # Compute pos of keypoints on held asset, and fixed asset in world frame
        held_base_pos, held_base_quat = factory_utils.get_held_base_pose(
            self.held_pos,
            self.held_quat,
            self.cfg_task.name,
            self.cfg_task.fixed_asset_cfg,
            self.num_envs,
            self.device,
        )
        target_held_base_pos, target_held_base_quat = factory_utils.get_target_held_base_pose(
            self.fixed_pos,
            self.fixed_quat,
            self.cfg_task.name,
            self.cfg_task.fixed_asset_cfg,
            self.num_envs,
            self.device,
        )

        keypoints_held = torch.zeros((self.num_envs, self.cfg_task.num_keypoints, 3), device=self.device)
        keypoints_fixed = torch.zeros((self.num_envs, self.cfg_task.num_keypoints, 3), device=self.device)
        offsets = factory_utils.get_keypoint_offsets(self.cfg_task.num_keypoints, self.device)
        keypoint_offsets = offsets * self.cfg_task.keypoint_scale
        for idx, keypoint_offset in enumerate(keypoint_offsets):
            keypoints_held[:, idx] = torch_utils.tf_combine(
                held_base_quat,
                held_base_pos,
                torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1),
                keypoint_offset.repeat(self.num_envs, 1),
            )[1]
            keypoints_fixed[:, idx] = torch_utils.tf_combine(
                target_held_base_quat,
                target_held_base_pos,
                torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device).unsqueeze(0).repeat(self.num_envs, 1),
                keypoint_offset.repeat(self.num_envs, 1),
            )[1]
        if self.cfg_task.name == "peg_insert":
            # Being below the rim is only progress inside of the hole. Otherwise, lowering the peg next to the socket
            # would be rewarded more than resting it on the rim.
            xy_dist = torch.norm(held_base_pos[:, :2] - target_held_base_pos[:, :2], dim=-1)
            z_disp = held_base_pos[:, 2] - target_held_base_pos[:, 2]
            below_rim = (self.cfg_task.fixed_asset_cfg.height - z_disp).clamp(min=0.0)
            # same xy threshold as in _get_curr_successes
            keypoints_held[..., 2] += (below_rim * (xy_dist > 0.0025))[:, None]
        keypoint_dist = torch.norm(keypoints_held - keypoints_fixed, p=2, dim=-1).mean(-1)

        a0, b0 = self.cfg_task.keypoint_coef_baseline
        a1, b1 = self.cfg_task.keypoint_coef_coarse
        a2, b2 = self.cfg_task.keypoint_coef_fine
        # Action penalties.
        action_penalty_ee = torch.norm(self.actions, p=2)
        action_grad_penalty = torch.norm(self.actions - self.prev_actions, p=2, dim=-1)
        curr_engaged = self._get_curr_successes(success_threshold=self.cfg_task.engage_threshold, check_rot=False)

        # Penalize ee being too close to fixed asset based on rel. height
        ee_fixed_asset_rel_height = (self.fingertip_midpoint_pos - self.fixed_pos_obs_frame)[:, 2]
        too_close = torch.where(
            ee_fixed_asset_rel_height < self.cfg_task.too_close_penalty_threshold,
            1.0,
            0.0,
        )

        rew_dict = {
            "kp_baseline": factory_utils.squashing_fn(keypoint_dist, a0, b0),
            "kp_coarse": factory_utils.squashing_fn(keypoint_dist, a1, b1),
            "kp_fine": factory_utils.squashing_fn(keypoint_dist, a2, b2),
            "action_penalty_ee": action_penalty_ee,
            "action_grad_penalty": action_grad_penalty,
            "curr_engaged": curr_engaged.float(),
            "curr_success": curr_successes.float(),
            "too_close_penalty": too_close.float(),
        }
        rew_scales = {
            "kp_baseline": 1.0,
            "kp_coarse": 1.0,
            "kp_fine": 1.0,
            "action_penalty_ee": -self.cfg_task.action_penalty_ee_scale,
            "action_grad_penalty": -self.cfg_task.action_grad_penalty_scale,
            "curr_engaged": 1.0,
            "curr_success": 1.0,
            "too_close_penalty": -self.cfg_task.too_close_penalty_scale,
        }
        return rew_dict, rew_scales

    def _set_debug_vis_impl(self, debug_vis: bool):
        super()._set_debug_vis_impl(debug_vis)
        if debug_vis and self._keypoint_visualizer is None:
            self._keypoint_visualizer = KeypointVisualizer(offset=self.cfg.marker_offset)

    def _debug_vis_callback(self, event):
        super()._debug_vis_callback(event)
        if self._keypoint_visualizer is None or not hasattr(self, "fingertip_midpoint_pos"):
            return

        ft_pos_w = self.fingertip_midpoint_pos + self.scene.env_origins
        ft_quat = self.fingertip_midpoint_quat
        # not set before the first observation; on the real system there is no ground truth
        gt_contact = getattr(self, "_gt_contact", None)
        gt_mm = self.gt_keypoints_mm if gt_contact is not None else None
        self._keypoint_visualizer.show("gt", gt_mm, ft_pos_w, ft_quat, mask=gt_contact)
        pred_mm = getattr(self, "_pred_keypoints_mm", None)
        self._keypoint_visualizer.show("pred", pred_mm, ft_pos_w, ft_quat, mask=getattr(self, "_pred_visible", None))
