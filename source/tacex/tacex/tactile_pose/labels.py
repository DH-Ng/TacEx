"""Keypoint labels of the held object, expressed in the fingertip ("TCP") frame.

Two keypoints lie on the symmetry axis of the object: ``[0]`` = top end, ``[1]`` = bottom end. They fix position and
axis direction. The rotation about the axis is left out on purpose: it cannot be observed for these objects.

Quaternions are (x, y, z, w).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ObjectGeometry:
    """Symmetry axis of a held object in the frame of its USD asset (meters)."""

    axis_xy: tuple[float, float]
    z_bottom: float
    z_top: float
    diameter: float
    """Width the gripper grasps."""

    @property
    def length(self) -> float:
        return self.z_top - self.z_bottom


# the parts of the assembly tasks (tacex_tasks.assembly), from their keypoint configs and meshes
OBJECTS: dict[str, ObjectGeometry] = {
    "peg": ObjectGeometry(axis_xy=(0.0, 0.0), z_bottom=0.0, z_top=0.050, diameter=0.008),
    # medium gear with the grasp stick: grasped between the two flats of the stick
    "gear": ObjectGeometry(axis_xy=(0.02025, 0.0), z_bottom=0.005, z_top=0.055, diameter=0.016),
    "nut": ObjectGeometry(axis_xy=(0.0, 0.0), z_bottom=0.010, z_top=0.023, diameter=0.024),
}
OBJECT_NAMES = tuple(OBJECTS)
NUM_KEYPOINTS = 2

# sensors a model can look at (value of the --sensors flags), in the order of the model input
SENSOR_SETS = {"right": ("right",), "left": ("left",), "both": ("left", "right")}


def shard_key(key: str, side: str) -> str:
    """Name of ``rgb``/``ref``/``contact`` of a sensor in a shard. The right sensor has no suffix."""
    return key if side == "right" else f"{key}_{side}"


def quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotates ``vec`` (..., 3) by ``quat`` (..., 4). Both are broadcast against each other."""
    shape = torch.broadcast_shapes(quat.shape[:-1], vec.shape[:-1])
    quat, vec = quat.expand(*shape, 4), vec.expand(*shape, 3)
    u, w = quat[..., :3], quat[..., 3:]
    t = 2.0 * torch.linalg.cross(u, vec)
    return vec + w * t + torch.linalg.cross(u, t)


def quat_conjugate(quat: torch.Tensor) -> torch.Tensor:
    return torch.cat((-quat[..., :3], quat[..., 3:]), dim=-1)


def object_keypoints_world(name: str, pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """Keypoints (N, 2, 3) in the frame of ``pos``/``quat`` (N, 3)/(N, 4), i.e. the object's root pose. In meters."""
    geom = OBJECTS[name]
    local = pos.new_tensor([[*geom.axis_xy, geom.z_top], [*geom.axis_xy, geom.z_bottom]])
    return pos[:, None, :] + quat_apply(quat[:, None, :], local[None])


def to_fingertip_frame(points: torch.Tensor, ft_pos: torch.Tensor, ft_quat: torch.Tensor) -> torch.Tensor:
    """Points (N, K, 3) in meters -> fingertip frame in **millimeters**."""
    return quat_apply(quat_conjugate(ft_quat)[:, None, :], points - ft_pos[:, None, :]) * 1000.0


def from_fingertip_frame(keypoints_mm: torch.Tensor, ft_pos: torch.Tensor, ft_quat: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`to_fingertip_frame`: keypoints (N, K, 3) in mm -> points in meters."""
    return quat_apply(ft_quat[:, None, :], keypoints_mm / 1000.0) + ft_pos[:, None, :]


def keypoint_errors(pred_mm: torch.Tensor, gt_mm: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-sample errors for keypoints (N, 2, 3).

    Returns ``dist_mm`` (N,) mean euclidean keypoint error, ``xyz_mm`` (N, 3) mean absolute error per fingertip-frame
    axis and ``angle_deg`` (N,) error of the object axis direction.
    """
    diff = pred_mm - gt_mm
    axis_pred = torch.nn.functional.normalize(pred_mm[:, 0] - pred_mm[:, 1], dim=-1)
    axis_gt = torch.nn.functional.normalize(gt_mm[:, 0] - gt_mm[:, 1], dim=-1)
    cos = (axis_pred * axis_gt).sum(-1).clamp(-1.0, 1.0)
    return {
        "dist_mm": diff.norm(dim=-1).mean(dim=-1),
        "xyz_mm": diff.abs().mean(dim=1),
        "angle_deg": torch.rad2deg(torch.acos(cos)),
    }


def format_errors(errors: dict[str, torch.Tensor]) -> str:
    x, y, z = errors["xyz_mm"].mean(0).tolist()
    return (
        f"keypoint {errors['dist_mm'].mean().item():.2f} mm (x {x:.2f}, y {y:.2f}, z {z:.2f}),"
        f" axis {errors['angle_deg'].mean().item():.2f} deg"
    )
