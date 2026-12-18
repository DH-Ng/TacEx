"""Draws the box which limits end-effector targets in Newton viewers (``--viz newton_gl``).

:class:`~tacex.articulation.TacExRobot` adds it for :attr:`~tacex.articulation.TacExRobotCfg.workspace_limits`. Only
the position box is drawn, not the tilt limit.
"""

from __future__ import annotations

import torch
import warp as wp

import isaaclab.utils.math as math_utils

# corner i has the upper x/y/z bound if bit 0/1/2 of i is set
_EDGES = [(i, i | bit) for i in range(8) for bit in (1, 2, 4) if not i & bit]
_FACES = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
_COLOR = (1.0, 0.6, 0.0)
_FACE_OPACITY = 0.12


class NewtonWorkspaceVis:
    """One box per env, with a "Show Workspace" checkbox in the panel of the Newton viewers.

    Does nothing for other visualizers. The boxes are drawn in the root frame of the robot.
    """

    def __init__(self, visible: bool = False) -> None:
        """
        Args:
            visible: Initial state of the checkbox.
        """
        self._initial = visible
        self._viewers: list = []  # [viewer, visible]
        self._boxes: torch.Tensor | None = None

    def update(self, lower: torch.Tensor, upper: torch.Tensor, root_pose_w: torch.Tensor) -> bool:
        """Set the boxes and redraw them if they changed.

        Args:
            lower: Lower corners in the root frame [m], shape (num_envs, 3) or (3,).
            upper: Upper corners in the root frame [m], same shape.
            root_pose_w: Root poses of the robot (pos, quat as x, y, z, w) in the world frame, shape (num_envs, 7).

        Returns:
            True once the box is attached to the visualizers, which are created after the scene.
        """
        # lazy import: must not be imported before the simulation app is launched
        from isaaclab.sim import SimulationContext

        visualizers = SimulationContext.instance().visualizers
        if not visualizers:
            return False
        new_viewers = self._attach(visualizers) if self._boxes is None else []
        boxes = torch.cat((lower.expand(len(root_pose_w), 3), upper.expand(len(root_pose_w), 3), root_pose_w), dim=-1)
        changed = self._boxes is None or not torch.equal(boxes, self._boxes)
        if changed:
            self._boxes = boxes.clone()
        for viewer, visible in self._viewers if changed else new_viewers:
            self._draw(viewer, visible)
        return True

    def _attach(self, visualizers) -> list:
        for visualizer in visualizers:
            # Isaac Lab has no public access to the viewer of a visualizer
            viewer = getattr(visualizer, "_viewer", None)
            if not hasattr(viewer, "log_lines") or not hasattr(visualizer, "register_ui_callback"):
                continue
            if getattr(viewer, "_has_workspace_vis", False):
                continue
            viewer._has_workspace_vis = True
            entry = [viewer, self._initial]
            self._viewers.append(entry)

            def draw(imgui, entry=entry):
                changed, entry[1] = imgui.checkbox("Show Workspace", entry[1])
                if changed:
                    self._draw(*entry)

            visualizer.register_ui_callback(draw, position="rendering")
        return self._viewers

    def _draw(self, viewer, visible: bool) -> None:
        """Draws (or hides) the edges as lines and the faces as transparent planes."""
        if not visible:
            viewer.log_lines("/tacex/workspace/edges", None, None, None)
        lower, upper, pos, quat = self._boxes.split((3, 3, 3, 4), dim=-1)
        num_envs = len(pos)
        upper_bit = torch.tensor([[bool((i >> axis) & 1) for axis in range(3)] for i in range(8)], device=pos.device)
        corners_b = torch.where(upper_bit, upper[:, None], lower[:, None])
        corners = math_utils.quat_apply(quat.repeat_interleave(8, dim=0), corners_b.reshape(-1, 3))
        corners = corners.view(num_envs, 8, 3) + pos[:, None]

        # the viewer can shift envs apart and can render only some of them
        if getattr(viewer, "world_offsets", None) is not None:
            corners += wp.to_torch(viewer.world_offsets).to(corners)[:num_envs, None]
        visible_envs = getattr(viewer, "_visible_worlds", None)
        if visible_envs is not None:
            corners = corners[sorted(i for i in visible_envs if i < num_envs)]
        corners = corners.cpu()

        device = viewer.device
        if visible:
            edges = torch.tensor(_EDGES)
            starts, ends = (corners[:, edges[:, i]].reshape(-1, 3).numpy() for i in (0, 1))
            viewer.log_lines(
                "/tacex/workspace/edges",
                wp.array(starts, dtype=wp.vec3, device=device),
                wp.array(ends, dtype=wp.vec3, device=device),
                _COLOR,
            )
        triangles = torch.tensor([tri for a, b, c, d in _FACES for tri in ((a, b, c), (a, c, d))])
        indices = (triangles[None] + 8 * torch.arange(len(corners))[:, None, None]).reshape(-1)
        viewer.log_mesh(
            "/tacex/workspace/faces",
            wp.array(corners.reshape(-1, 3).numpy(), dtype=wp.vec3, device=device),
            wp.array(indices.numpy(), dtype=wp.int32, device=device),
            hidden=not visible,
            backface_culling=False,
            color=_COLOR,
            opacity=_FACE_OPACITY,
        )
