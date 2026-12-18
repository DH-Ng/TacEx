from __future__ import annotations

import dataclasses

from isaaclab.assets import ArticulationCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.utils import configclass

from ..workspace_limits import WorkspaceLimitsCfg
from .tacex_robot import TacExRobot


@configclass
class TacExRobotCfg(ArticulationCfg):
    """Configuration for :class:`TacExRobot`."""

    class_type: type = TacExRobot

    ik_controller_cfg: DifferentialIKControllerCfg = DifferentialIKControllerCfg(
        command_type="pose", use_relative_mode=False, ik_method="dls"
    )
    """Differential IK controller settings."""

    newton_gelpad_checkbox: bool | None = False
    """Initial state of the "Show Gelpads" checkbox which the robot adds to Newton viewers (``--viz newton_gl``).

    None: no checkbox. Has no effect with other visualizers.
    """

    workspace_limits: WorkspaceLimitsCfg | None = None
    """Limits of the targets of :meth:`TacExRobot.set_ee_pose_target`. None: not limited.

    Joint position targets are not affected.
    """

    newton_workspace_checkbox: bool | None = False
    """Initial state of the "Show Workspace" checkbox which the robot adds to Newton viewers (``--viz newton_gl``).

    None: no checkbox. Only used if :attr:`workspace_limits` is set.
    """

    ik_body_name: str = "TCP"
    """Body whose frame is controlled by IK."""

    ik_joint_names: list[str] = ["panda_joint.*"]
    """Joints (regex) driven by IK. Other joints stay under joint control (e.g., gripper fingers)."""

    ee_offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Position of the controlled frame relative to :attr:`ik_body_name`."""

    ee_offset_rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """Orientation (x, y, z, w) of the controlled frame relative to :attr:`ik_body_name`."""

    @classmethod
    def from_articulation_cfg(cls, cfg: ArticulationCfg, **kwargs) -> TacExRobotCfg:
        """Wrap an existing :class:`ArticulationCfg` (e.g., a Franka asset cfg); ``kwargs`` override fields."""
        values = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg) if f.name != "class_type"}
        values.update(kwargs)
        return cls(**values)
