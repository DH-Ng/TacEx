# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
import math

import pytest
import torch

from tacex.tactile_pose import TactilePoseNet, labels, load_model, save_checkpoint
from tacex.tactile_pose.estimator import (
    TactileFeatureExtractor,
    TactileFeatureExtractorCfg,
    add_keypoint_noise,
    make_features,
)


def test_keypoints_use_xyzw_quaternions():
    # 90 deg about x: the axis of the part, z, points along -y
    quat = torch.tensor([[math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)]])
    kp = labels.object_keypoints_world("peg", torch.zeros(1, 3), quat)
    torch.testing.assert_close(kp[0, 0], torch.tensor([0.0, -0.05, 0.0]), atol=1e-6, rtol=0)


def test_fingertip_frame_roundtrip():
    quat = torch.nn.functional.normalize(torch.randn(5, 4), dim=-1)
    pos, points = torch.randn(5, 3), torch.randn(5, 2, 3)
    local = labels.to_fingertip_frame(points, pos, quat)
    torch.testing.assert_close(labels.from_fingertip_frame(local, pos, quat), points, atol=1e-5, rtol=0)


@pytest.mark.parametrize("sensors,modality,channels", [(("right",), "rgb", 3), (("left", "right"), "depth", 1)])
def test_checkpoint_roundtrip(tmp_path, sensors, modality, channels):
    model = TactilePoseNet(res=(32, 24), sensors=sensors, channels=channels, modality=modality)
    save_checkpoint(model, tmp_path / "m.pt", ["peg"])
    loaded = load_model(tmp_path / "m.pt", object_name="peg")
    assert (loaded.sensors, loaded.channels, loaded.input_type) == (sensors, channels, model.input_type)
    with pytest.raises(ValueError):
        load_model(tmp_path / "m.pt", object_name="nut")


def test_extractor_trains_and_loads_frozen(tmp_path):
    cfg = TactileFeatureExtractorCfg(save_step_frequency=2)
    args = ("cpu", str(tmp_path), "peg", "rgb", ("left", "right"), (32, 24))
    extractor = TactileFeatureExtractor(cfg, *args)
    images, kp = torch.rand(4, 2, 24, 32, 3) - 0.5, torch.randn(4, 2, 3) * 10
    assert extractor.train_step(images, kp, torch.zeros(4, dtype=torch.bool)) is None
    with torch.inference_mode():  # how RL libraries step the env
        for _ in range(2):
            assert torch.isfinite(extractor.train_step(images, kp, torch.ones(4, dtype=torch.bool)))
    frozen = TactileFeatureExtractor(TactileFeatureExtractorCfg(train=False, load_checkpoint=True), *args)
    pred, prob = frozen.predict(images)
    assert pred.shape == (4, 2, 3) and prob.shape == (4,)


def test_features_are_zero_without_contact():
    features = make_features(torch.ones(2, 2, 3), torch.tensor([0.9, 0.1]))
    noisy = add_keypoint_noise(features, torch.ones(2, 1, 3), 0.5)
    assert features.shape == (2, 7)
    assert not torch.equal(noisy[0, :6], features[0, :6])
    assert not noisy[1, :6].any()
