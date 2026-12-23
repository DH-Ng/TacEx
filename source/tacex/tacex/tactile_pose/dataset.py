"""Dataset shards (same format for simulated and real data) and training augmentation.

A shard is a ``.pt`` file with a dict:

- ``rgb``, ``ref``: uint8 (N, H, W, 3), tactile images and the no-contact reference belonging to each
- ``kp_mm``: float (N, 2, 3), keypoints in the fingertip frame
- ``contact``: bool (N,)
- ``rgb_left``, ``ref_left``, ``contact_left``: the same for the left sensor. A shard holds the keys of the sensors
  which were recorded (``rgb``, ``ref``, ``contact`` belong to the right one)
- ``obj_id``: long (N,), index into ``labels.OBJECT_NAMES``
- ``episode``: long (N,), samples of one grasp/episode share it (used for the train/val split)
- ``meta``: dict with at least ``run_id`` and ``source`` ("sim" or "real"), see :data:`RUN_KEYS`
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.transforms.functional import gaussian_blur

from .labels import shard_key
from .preprocess import resize, to_uint8, to_unit_nchw

KEYS = ("rgb", "ref", "kp_mm", "contact", "obj_id", "episode")
SENSOR_KEYS = ("rgb", "ref", "contact")
RUN_KEYS = ("source", "object", "grasp_ranges", "randomize", "background_dir", "physics", "commit", "sim2real_commit")
"""Entries of the shard ``meta`` which are kept with a model, as far as a shard has them."""

MAX_GRASP_DISTANCE_MM = 20.0
"""Samples whose part axis is further from the fingertip are dropped: the part was not in the gripper."""


def held_mask(kp_mm: torch.Tensor) -> torch.Tensor:
    """(N,) bool: the axis of the part, from keypoint 0 to 1 of ``kp_mm`` (N, 2, 3), passes close to the fingertip."""
    top, axis = kp_mm[:, 0], kp_mm[:, 1] - kp_mm[:, 0]
    along = (-(top * axis).sum(-1) / axis.square().sum(-1).clamp_min(1e-9)).clamp(0.0, 1.0)
    return (top + along[:, None] * axis).norm(dim=-1) <= MAX_GRASP_DISTANCE_MM


def save_shard(path: Path, data: dict[str, torch.Tensor], meta: dict):
    torch.save({**{key: value.cpu() for key, value in data.items()}, "meta": meta}, path)


def trained_grasp_ranges(runs: dict[str, dict], object_name: str) -> tuple[float, ...] | None:
    """Largest ``grasp_ranges`` (axial mm, lateral mm, tilt deg) over the ``runs`` of a part, None if none has them."""
    ranges = [r["grasp_ranges"] for r in runs.values() if r.get("object") == object_name and "grasp_ranges" in r]
    return tuple(map(max, zip(*ranges))) if ranges else None


def _resize_uint8(img: torch.Tensor, res: tuple[int, int]) -> torch.Tensor:
    if (img.shape[2], img.shape[1]) == tuple(res):
        return img
    return torch.cat([to_uint8(resize(to_unit_nchw(chunk), res).permute(0, 2, 3, 1)) for chunk in img.split(1024)])


def load_shards(
    paths: list[str], res: tuple[int, int], sensors: tuple[str, ...] = ("right",)
) -> dict:
    """Concatenates all shards of the given files/directories, images resized to ``res`` (width, height).

    ``rgb``, ``ref`` (N, S, H, W, 3) and ``contact`` (N, S) hold the S ``sensors`` in the given order.
    ``episode`` is renumbered so that it is unique over all runs. ``runs`` maps each run id to its :data:`RUN_KEYS`
    and its ``num_samples``.
    """
    files: list[Path] = []
    for path in map(Path, paths):
        files += sorted(path.glob("*.pt")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No .pt shards found in {paths}")

    parts: dict[str, list[torch.Tensor]] = {key: [] for key in KEYS}
    episode_ids: dict[tuple[str, int], int] = {}
    runs: dict[str, dict] = {}
    dropped = 0
    for file in files:
        shard = torch.load(file, map_location="cpu", weights_only=True)
        run_id = str(shard["meta"]["run_id"])
        run = runs.setdefault(run_id, {"num_samples": 0})
        run.update({key: shard["meta"][key] for key in RUN_KEYS if key in shard["meta"]})
        held = held_mask(shard["kp_mm"])
        dropped += int((~held).sum())
        shard.update({key: value[held] for key, value in shard.items() if torch.is_tensor(value)})
        run["num_samples"] += len(shard["episode"])
        shard["episode"] = torch.tensor(
            [episode_ids.setdefault((run_id, e), len(episode_ids)) for e in shard["episode"].tolist()],
            dtype=torch.long,
        )
        missing = [side for side in sensors if shard_key("rgb", side) not in shard]
        if missing:
            raise KeyError(f"{file} has no data of the {missing} sensor, collect it with collect_sim.py --sensors.")
        for key in SENSOR_KEYS:
            values = [shard[shard_key(key, side)] for side in sensors]
            if key != "contact":
                values = [_resize_uint8(value, res) for value in values]
            shard[key] = torch.stack(values, dim=1)
        for key in KEYS:
            parts[key].append(shard[key])
    if dropped:
        print(f"[INFO] Dropped {dropped} samples with the part not in the gripper.")
    return {**{key: torch.cat(value) for key, value in parts.items()}, "runs": runs}


def augment(rgb: torch.Tensor, ref: torch.Tensor, contact: torch.Tensor, num_sensors: int = 1):
    """Randomizes a batch to cover differences between the simulated and real sensors.

    Args:
        rgb, ref: (N, 3, H, W) in [0, 1].
        contact: (N,) bool.
        num_sensors: Consecutive images which belong to one sample. They become no-contact samples together.

    Returns:
        The difference images and the contact flags (some samples are turned into no-contact samples).
    """
    n, _, h, w = rgb.shape
    device = rgb.device

    def uniform(low, high, *shape):
        return torch.rand(shape, device=device) * (high - low) + low

    # no-contact samples, which hardly occur while an object is grasped
    empty = (torch.rand(n // num_sensors, device=device) < 0.08).repeat_interleave(num_sensors)
    rgb = torch.where(empty[:, None, None, None], ref, rgb)
    contact = contact & ~empty

    # strength and color of the contact signal
    diff = (rgb - ref) * uniform(0.6, 1.6, n, 1, 1, 1) * uniform(0.75, 1.25, n, 3, 1, 1)
    rgb = ref + diff
    # illumination drift between the reference and the current image
    rgb = rgb * uniform(0.95, 1.05, n, 3, 1, 1) + uniform(-0.015, 0.015, n, 3, 1, 1)
    # optics
    if torch.rand(()) < 0.5:
        sigma = float(uniform(0.2, 1.2, 1))
        rgb, ref = gaussian_blur(rgb, [5, 5], [sigma, sigma]), gaussian_blur(ref, [5, 5], [sigma, sigma])
    # camera noise
    rgb = rgb + torch.randn_like(rgb) * uniform(0.0, 0.015, n, 1, 1, 1)
    ref = ref + torch.randn_like(ref) * uniform(0.0, 0.005, n, 1, 1, 1)
    diff = rgb.clamp(0, 1) - ref.clamp(0, 1)
    # small calibration error of crop/mounting: at most about one pixel
    theta = torch.eye(2, 3, device=device).repeat(n, 1, 1)
    theta[:, 0, 2] = uniform(-2.0 / w, 2.0 / w, n)
    theta[:, 1, 2] = uniform(-2.0 / h, 2.0 / h, n)
    grid = F.affine_grid(theta, list(diff.shape), align_corners=False)
    diff = F.grid_sample(diff, grid, padding_mode="border", align_corners=False)
    return diff, contact
