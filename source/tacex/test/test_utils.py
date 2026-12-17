"""Tests for the marker, preprocessing, comparison and range fitting utilities.

Run with the Isaac Lab python:
    python -m pytest source/tacex/test/test_utils.py -v
"""

import contextlib

from isaaclab.app import launch_simulation

# launch omniverse app (importing tacex needs it)
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, {"headless": True, "enable_cameras": True}))

"""Rest everything follows."""

import math
import numpy as np
import torch
from types import SimpleNamespace

import cv2
import pytest
from skimage.metrics import structural_similarity

from tacex.simulation_approaches.fots.fots_marker_sim import FOTSMarkerSimulator, generate_patch_array
from tacex.utils import (
    MarkerAugmentation,
    MarkerAugmentationCfg,
    MarkerImageCfg,
    TactileImageAugmentation,
    TactileImageAugmentationCfg,
    comparison_grid,
    difference_image,
    fit_augmentation_ranges,
    image_metrics,
    load_images,
    marker_displacements,
    marker_error,
    marker_flow_features,
    marker_strain,
    normalize_images,
    overlay_markers,
    render_marker_image,
    render_markers,
    resize_images,
)

DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]


def _grid(num_envs=2):
    """(N, M, 2) marker grid inside a 320x240 image."""
    y, x = torch.meshgrid(torch.arange(30.0, 220.0, 30.0), torch.arange(30.0, 300.0, 30.0), indexing="ij")
    return torch.stack((x, y), dim=-1).reshape(1, -1, 2).repeat(num_envs, 1, 1)


def _motion(num_envs=2):
    return _grid(num_envs)[:, None].repeat(1, 2, 1, 1)


"""
Marker rendering.
"""


@pytest.mark.parametrize("device", DEVICES)
def test_render_markers_matches_cpu_renderer(device):
    torch.manual_seed(0)
    positions = _grid() + 4.0 * torch.rand_like(_grid()) - 2.0
    images = render_markers(positions.to(device))
    assert images.shape == (2, 240, 320) and images.device == torch.device(device)
    reference_sim = SimpleNamespace(patch_array_dict=generate_patch_array())
    for env in range(2):
        reference = FOTSMarkerSimulator.draw_markers(reference_sim, positions[env].numpy())
        reference = torch.from_numpy(reference).float() / 255.0
        ours = images[env].cpu()
        assert (ours - reference).abs().mean() < 0.005
        dark, dark_reference = ours < 0.5, reference < 0.5
        assert (dark & dark_reference).sum() / (dark | dark_reference).sum() > 0.85


def test_render_markers_position_and_envs():
    positions = torch.tensor([[[10.0, 5.0]], [[20.5, 12.0]]])
    images = render_markers(positions, image_size=(32, 24))
    ys, xs = torch.meshgrid(torch.arange(24.0), torch.arange(32.0), indexing="ij")
    for env in range(2):
        weight = 1.0 - images[env]
        center = torch.stack(((weight * xs).sum(), (weight * ys).sum())) / weight.sum()
        torch.testing.assert_close(center, positions[env, 0], atol=1e-3, rtol=0)


def test_render_markers_skips_hidden_invalid_and_outside():
    positions = torch.tensor([[[float("nan"), 5.0], [-50.0, 5.0], [10.0, 10.0], [400.0, 400.0]]])
    visible = torch.tensor([[True, True, False, True]])
    assert (render_markers(positions, (32, 24), visible=visible) == 1.0).all()
    assert (render_markers(torch.zeros(2, 0, 2), (32, 24)) == 1.0).all()
    # partially outside: drawn, without wrapping to the other side
    edge = render_markers(torch.tensor([[[-1.0, 10.0]]]), (32, 24))
    assert edge[0, 10, 0] < 0.5 and (edge[0, :, 16:] == 1.0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_overlay_markers(device):
    images = torch.rand(2, 24, 32, 3, device=device)
    original = images.clone()
    out = overlay_markers(images, _grid().to(device))
    assert out.shape == images.shape and torch.equal(images, original)
    assert (out <= images + 1e-6).all() and out.mean() < images.mean()


"""
Marker features and augmentation.
"""


def test_marker_flow_features_recovers_transform():
    motion = _motion()
    points = motion[:, 0]
    center = points.mean(dim=1, keepdim=True)
    angle, scale = 0.1, 1.05
    rotation = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    shift = torch.tensor([3.0, -2.0])
    motion[:, 1] = scale * (points - center) @ rotation.T + center + shift
    features = marker_flow_features(motion)
    torch.testing.assert_close(features["shear"], shift.expand(2, 2), atol=1e-3, rtol=0)
    torch.testing.assert_close(features["twist"], torch.full((2,), angle))
    torch.testing.assert_close(features["dilation"], torch.full((2,), scale - 1.0), atol=1e-5, rtol=0)
    assert (features["residual"] < 1e-3).all()
    torch.testing.assert_close(marker_displacements(motion), motion[:, 1] - motion[:, 0])


def test_marker_flow_features_visibility():
    motion = _motion()
    motion[:, 1] += 2.0
    motion[:, 1, 0] = float("nan")
    visible = torch.ones(motion.shape[0], motion.shape[2], dtype=torch.bool)
    visible[:, 0] = False
    visible[1] = False
    features = marker_flow_features(motion, visible)
    torch.testing.assert_close(features["shear"], torch.tensor([[2.0, 2.0], [0.0, 0.0]]), atol=1e-3, rtol=0)
    for name in ("twist", "dilation", "residual"):
        torch.testing.assert_close(features[name], torch.zeros(2), atol=1e-4, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_marker_augmentation(device):
    motion = _motion().to(device)
    motion[:, 1] += 1.0
    original = motion.clone()

    out, visible = MarkerAugmentation(MarkerAugmentationCfg(), 2, device)(motion)
    assert torch.equal(out, motion) and visible.all()

    aug = MarkerAugmentation(MarkerAugmentationCfg(offset_x_px=(2.0, 2.0), dropout_prob=(1.0, 1.0)), 2, device)
    out, visible = aug(motion)
    assert not visible.any()
    torch.testing.assert_close(out[:, 1], out[:, 0])
    torch.testing.assert_close(out[:, 0], motion[:, 0] + motion.new_tensor([2.0, 0.0]))

    cfg = MarkerAugmentationCfg(outlier_prob=(1.0, 1.0), outlier_max_px=4.0)
    out, visible = MarkerAugmentation(cfg, 2, device)(motion)
    assert visible.all() and torch.equal(out[:, 0], motion[:, 0])
    assert 0.0 < (out[:, 1] - motion[:, 1]).abs().max() <= 4.0

    out, _ = MarkerAugmentation(MarkerAugmentationCfg(jitter_std_px=(0.5, 0.5)), 2, device)(motion)
    assert (out[:, 1] - motion[:, 1]).std().item() == pytest.approx(0.5, rel=0.2)
    assert torch.equal(motion, original)


def test_marker_augmentation_reset_and_validation():
    torch.manual_seed(0)
    aug = MarkerAugmentation(MarkerAugmentationCfg(offset_x_px=(-5.0, 5.0)), 3, "cpu")
    before = aug.parameters["offset_x_px"].clone()
    aug.reset([1])
    after = aug.parameters["offset_x_px"]
    assert torch.equal(before[[0, 2]], after[[0, 2]]) and before[1] != after[1]
    with pytest.raises(ValueError):
        MarkerAugmentation(MarkerAugmentationCfg(dropout_prob=(0.0, 1.5)), 3, "cpu")
    with pytest.raises(ValueError):
        aug(torch.zeros(2, 2, 5, 2))


def test_marker_augmentation_layout():
    torch.manual_seed(0)
    # square around (10, 10), the current markers moved by 1 px along x
    initial = torch.tensor([[11.0, 10.0], [10.0, 11.0], [9.0, 10.0], [10.0, 9.0]])
    motion = torch.stack((initial, initial + torch.tensor([1.0, 0.0]))).expand(2, -1, -1, -1)

    out, _ = MarkerAugmentation(MarkerAugmentationCfg(rotation_deg=(90.0, 90.0)), 2, "cpu")(motion)
    torch.testing.assert_close(out[0, 0], initial.roll(-1, 0))
    torch.testing.assert_close(out[:, 1] - out[:, 0], torch.tensor([0.0, 1.0]).expand(2, 4, 2))

    aug = MarkerAugmentation(MarkerAugmentationCfg(position_noise_std_px=(0.5, 0.5)), 2, "cpu")
    out, _ = aug(motion)
    torch.testing.assert_close(out[:, 1] - out[:, 0], motion[:, 1] - motion[:, 0])
    assert not torch.equal(out[:, 0], motion[:, 0]) and torch.equal(aug(motion)[0], out)
    aug.reset([1])
    new, _ = aug(motion)
    assert torch.equal(new[0], out[0]) and not torch.equal(new[1], out[1])


def test_image_augmentation_transform_points():
    # a dot moves to the same place in the image as its position
    cfg = TactileImageAugmentationCfg(
        shift_x_px=(6.0, 6.0), shift_y_px=(-3.0, -3.0), rotation_deg=(20.0, 20.0), scale=(1.2, 1.2)
    )
    aug = TactileImageAugmentation(cfg, 2, "cpu")
    point = torch.tensor([50.0, 20.0]).expand(2, 1, 2)
    y, x = torch.meshgrid(torch.arange(60.0), torch.arange(80.0), indexing="ij")
    dot = torch.exp(-((x - 50.0) ** 2 + (y - 20.0) ** 2) / 8.0)
    out = aug(dot[None, ..., None].expand(2, -1, -1, 3))[0, ..., 0]
    center = torch.stack(((out * x).sum(), (out * y).sum())) / out.sum()
    torch.testing.assert_close(aug.transform_points(point, (80, 60))[0, 0], center, atol=0.1, rtol=0)


"""
Preprocessing.
"""


def test_preprocessing():
    images = torch.rand(2, 24, 32, 3)
    background = torch.rand(24, 32, 3)
    difference = difference_image(images, background)
    torch.testing.assert_close(difference, 0.5 + (images - background) / 2)
    assert (difference_image(images, images) == 0.5).all()
    clipped = difference_image(images, background, gain=10.0)
    assert clipped.min() >= 0 and clipped.max() <= 1
    with pytest.raises(ValueError):
        difference_image(images, torch.zeros(12, 16, 3))

    assert resize_images(images, (16, 12)).shape == (2, 12, 16, 3)
    same = resize_images(images, (32, 24))
    assert torch.equal(same, images) and same is not images
    normalized = normalize_images(images, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    torch.testing.assert_close(normalized, 2 * images - 1)


"""
Comparison.
"""


def test_image_metrics():
    torch.manual_seed(0)
    real = torch.rand(2, 48, 64, 3)
    sim = (real + 0.1 * torch.randn_like(real)).clamp(0, 1)
    metrics = image_metrics(sim, real)
    for env in range(2):
        # skimage averages over the same fully covered windows
        expected = structural_similarity(
            sim[env].numpy(),
            real[env].numpy(),
            data_range=1.0,
            channel_axis=2,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
        assert metrics["ssim"][env].item() == pytest.approx(expected, abs=1e-4)
    torch.testing.assert_close(metrics["mae"], (sim - real).abs().mean(dim=(1, 2, 3)))
    torch.testing.assert_close(metrics["psnr"], -20 * torch.log10(metrics["rmse"]))
    identical = image_metrics(real, real)
    torch.testing.assert_close(identical["ssim"], torch.ones(2))
    assert (identical["mae"] == 0).all()


def test_marker_error_and_grid():
    sim = _grid(3)
    real = sim + torch.tensor([3.0, 4.0])
    visible = torch.ones(sim.shape[:2], dtype=torch.bool)
    visible[2] = False
    errors = marker_error(sim, real, visible)
    for name in ("mean", "max"):
        torch.testing.assert_close(errors[name][:2], torch.full((2,), 5.0))
        assert torch.isnan(errors[name][2])

    images = torch.rand(2, 24, 32, 3)
    grid = comparison_grid(images, images)
    assert grid.shape == (48, 96, 3)
    assert torch.equal(grid[24:, :32], images[1]) and (grid[:, 64:] == 0).all()


"""
Range fitting.
"""


def _background():
    y, x = torch.meshgrid(torch.linspace(0, 1, 60), torch.linspace(0, 1, 80), indexing="ij")
    return torch.stack((0.3 + 0.3 * x, 0.3 + 0.3 * y, 0.6 - 0.3 * x * y), dim=-1)


def test_fit_augmentation_ranges_recovers_ranges():
    torch.manual_seed(0)
    num = 200
    truth = TactileImageAugmentationCfg(channel_gain=(0.9, 1.1), contrast=(0.8, 1.2), noise_std=(0.01, 0.01))
    background = _background()
    real = TactileImageAugmentation(truth, num, "cpu")(background.expand(num, -1, -1, -1))
    fitted = fit_augmentation_ranges(real, background, percentiles=(0.0, 100.0))
    assert fitted.channel_gain == pytest.approx(truth.channel_gain, abs=0.01)
    # contrast is fitted as one value over channels with different gains
    assert fitted.contrast == pytest.approx(truth.contrast, abs=0.05)
    assert fitted.noise_std[0] == pytest.approx(0.01, rel=0.3)
    assert fitted.noise_std[1] == pytest.approx(0.01, rel=0.3)
    assert fitted.brightness is None and fitted.blur_sigma_px is None
    # the result can be used directly
    TactileImageAugmentation(fitted, 2, "cpu")


def test_fit_augmentation_ranges_limited_data():
    uniform = torch.full((60, 80, 3), 0.5)
    fitted = fit_augmentation_ranges(torch.full((2, 60, 80, 3), 0.55), uniform)
    assert fitted.channel_gain == pytest.approx((1.1, 1.1))
    assert fitted.contrast is None and fitted.noise_std is None
    with pytest.raises(ValueError):
        fit_augmentation_ranges(torch.zeros(2, 30, 40, 3), uniform)


def test_load_images(tmp_path):
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    cv2.imwrite(str(tmp_path / "a.png"), rgb[..., ::-1])
    cv2.imwrite(str(tmp_path / "b.png"), np.zeros((48, 64, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        load_images(tmp_path)
    images = load_images(tmp_path, size=(32, 24))
    assert images.shape == (2, 24, 32, 3)
    torch.testing.assert_close(images[0, 0, 0], torch.tensor([1.0, 0.0, 0.0]))
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        load_images(tmp_path / "empty")


def _marker_grid() -> torch.Tensor:
    y, x = torch.meshgrid(torch.arange(40.0, 220, 40), torch.arange(40.0, 300, 40), indexing="ij")
    return torch.stack([x.flatten(), y.flatten()], dim=-1)[None]


def _advanced_cfg(**kwargs) -> MarkerImageCfg:
    """Advanced rendering with only the contact effects, plus ``kwargs``."""
    return MarkerImageCfg(**{"advanced": True, "variation": False, "speckle": False, "fringes": False, **kwargs})


def _dot_areas(motion: torch.Tensor, cfg: MarkerImageCfg, height_map: torch.Tensor | None = None) -> torch.Tensor:
    image = render_marker_image(motion, torch.ones(len(motion), 240, 320, 3), (320, 240), cfg, height_map)
    return (1.0 - image[..., 0]).sum(dim=(1, 2))


def test_marker_strain():
    initial = _marker_grid()
    shifted = torch.stack([initial, initial + 5.0], dim=1)
    torch.testing.assert_close(marker_strain(shifted), torch.zeros(1, initial.shape[1], 2, 2), atol=1e-4, rtol=0)
    scaled = torch.stack([initial, 1.1 * initial], dim=1)
    torch.testing.assert_close(
        marker_strain(scaled), (0.1 * torch.eye(2)).expand(1, initial.shape[1], 2, 2), atol=1e-4, rtol=0
    )


def test_render_marker_image_contact_effects():
    initial = _marker_grid()
    rest = torch.stack([initial, initial], dim=1)
    cfg = _advanced_cfg()
    flat, indented = torch.zeros(1, 24, 32), torch.full((1, 24, 32), -2.0)
    area = _dot_areas(rest, cfg, flat)
    assert _dot_areas(rest, cfg, indented) > 1.2 * area
    assert _dot_areas(torch.stack([initial, 1.15 * initial - 24.0], dim=1), cfg, flat) > 1.2 * area
    # disabled
    cfg = _advanced_cfg(indentation_growth=0.0)
    torch.testing.assert_close(_dot_areas(rest, cfg, indented), area)


def test_render_marker_image_variation():
    initial = _marker_grid()
    motion = torch.stack([initial, initial], dim=1).repeat(2, 1, 1, 1)
    images = torch.ones(2, 240, 320, 3)
    plain = render_marker_image(motion, images, (320, 240), _advanced_cfg())
    varied = render_marker_image(motion, images, (320, 240), _advanced_cfg(variation=True))
    assert not torch.allclose(plain, varied)
    # the same in all envs and frames, independent of the global random state
    torch.testing.assert_close(varied[0], varied[1])
    torch.rand(10)
    torch.testing.assert_close(render_marker_image(motion, images, (320, 240), _advanced_cfg(variation=True)), varied)
    # in chunks
    torch.testing.assert_close(render_marker_image(motion, images, (320, 240), _advanced_cfg(), chunk_size=1), plain)


def test_render_marker_image_speckle_and_fringes():
    motion = torch.tensor([[[[100.0, 100.0]], [[100.0, 100.0]]]])
    images = torch.full((1, 240, 320, 3), 0.5)
    plain = render_marker_image(motion, images, (320, 240), _advanced_cfg())

    speckled = render_marker_image(motion, images, (320, 240), _advanced_cfg(speckle=True))
    # specks only brighten the inside of the dot
    assert (speckled >= plain - 1e-6).all() and (speckled - plain).max() > 0.05
    torch.testing.assert_close(speckled[0, :90], plain[0, :90])

    fringed = render_marker_image(motion, images, (320, 240), _advanced_cfg(fringes=True))
    # red is dimmed below the dot, green left of it, blue above it
    for channel, (x, y) in enumerate(((100, 109), (91, 100), (100, 91))):
        assert fringed[0, y, x, channel] < 0.47
        assert fringed[0, 200 - y, 200 - x, channel] > 0.49
    # the center of the dot keeps its color
    torch.testing.assert_close(fringed[0, 100, 100], plain[0, 100, 100])


def test_render_marker_image_plain():
    initial = _marker_grid()
    rest = torch.stack([initial, initial], dim=1)
    stretched = torch.stack([initial, 1.15 * initial - 24.0], dim=1)
    indented = torch.full((1, 24, 32), -2.0)
    # no contact effects, variation, speckle or fringes
    area = _dot_areas(rest, MarkerImageCfg())
    torch.testing.assert_close(_dot_areas(rest, MarkerImageCfg(), indented), area)
    torch.testing.assert_close(_dot_areas(stretched, MarkerImageCfg()), area, rtol=0.01, atol=0)
    images = torch.ones(1, 240, 320, 3)
    torch.testing.assert_close(
        render_marker_image(rest, images, (320, 240), MarkerImageCfg()),
        render_marker_image(rest, images, (320, 240), _advanced_cfg()),
    )
