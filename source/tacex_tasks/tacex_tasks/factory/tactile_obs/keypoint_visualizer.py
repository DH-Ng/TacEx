"""Isaac Sim markers for predicted (blue) and ground truth (red) object keypoints and axis."""

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.math import quat_from_angle_axis

from . import keypoint_labels as labels

COLORS = {"pred": (0.0, 0.1, 0.9), "gt": (0.9, 0.0, 0.0)}
# axis line: radius and length past each end of the object (m). The markers at the object are mostly hidden inside it, the
# line ends are what can be compared. Ground truth is thinner and longer, so it stays visible if both coincide.
LINES = {"pred": (0.0008, 0.03), "gt": (0.0005, 0.045)}


def _create_markers(name: str, radius: float) -> VisualizationMarkers:
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=COLORS[name], opacity=0.6)
    return VisualizationMarkers(
        VisualizationMarkersCfg(
            prim_path=f"/World/Visuals/tactile_pose_{name}",
            markers={
                "top": sim_utils.SphereCfg(radius=radius, visual_material=material),
                "bottom": sim_utils.SphereCfg(radius=0.6 * radius, visual_material=material),
                "axis": sim_utils.CylinderCfg(radius=LINES[name][0], height=1.0, axis="Z", visual_material=material),
            },
        )
    )


class KeypointVisualizer:
    """Draws the object axis: large sphere at the top end, small one at the bottom end and a line through both which
    extends past the object.

    Args:
        offset: Shift of the markers in the world frame (m).
    """

    def __init__(self, offset: tuple[float, float, float] = (0.0, 0.0, 0.0), radius: float = 0.004):
        self.offset = offset
        # slightly different sizes, so that both stay visible when they overlap
        self.markers = {name: _create_markers(name, radius * s) for name, s in (("gt", 1.0), ("pred", 0.8))}

    def show(
        self,
        name: str,
        kp_mm: torch.Tensor | None,
        ft_pos_w: torch.Tensor,
        ft_quat_w: torch.Tensor,
        mask: torch.Tensor | None = None,
    ):
        """Shows keypoints (N, 2, 3) given in the fingertip frame. ``name``: "pred" or "gt".

        ``mask`` (N,) selects the envs to draw. Nothing is drawn if ``kp_mm`` is None or the mask is empty.
        """
        markers = self.markers[name]
        if kp_mm is not None and mask is not None:
            kp_mm, ft_pos_w, ft_quat_w = kp_mm[mask], ft_pos_w[mask], ft_quat_w[mask]
        if kp_mm is None or len(kp_mm) == 0:
            markers.set_visibility(False)
            return
        markers.set_visibility(True)

        points = labels.from_fingertip_frame(kp_mm.to(ft_pos_w), ft_pos_w, ft_quat_w)
        points = points + points.new_tensor(self.offset)
        top, bottom = points[:, 0], points[:, 1]
        n = len(points)

        direction = top - bottom
        length = direction.norm(dim=-1).clamp(min=1e-6)
        direction = direction / length[:, None]
        z_axis = direction.new_tensor([0.0, 0.0, 1.0]).expand_as(direction)
        rot_axis = torch.linalg.cross(z_axis, direction)
        sin = rot_axis.norm(dim=-1)
        # (anti-)parallel to z: any axis in the xy plane will do
        rot_axis = torch.where(sin[:, None] > 1e-6, rot_axis, rot_axis.new_tensor([1.0, 0.0, 0.0]))
        angle = torch.atan2(sin, direction[:, 2])
        line_quat = quat_from_angle_axis(angle, torch.nn.functional.normalize(rot_axis, dim=-1))

        identity = line_quat.new_tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1)
        scales = torch.ones((3 * n, 3), device=points.device)
        scales[2 * n :, 2] = length + 2 * LINES[name][1]
        markers.visualize(
            translations=torch.cat((top, bottom, (top + bottom) / 2)),
            orientations=torch.cat((identity, identity, line_quat)),
            scales=scales,
            marker_indices=torch.arange(3, device=points.device).repeat_interleave(n),
        )
