from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.utils import configclass

from .tacex_robot_cfg import TacExRobotCfg
from .tacex_uipc_robot import TacExUipcRobot

if TYPE_CHECKING:
    from tacex_uipc import UipcObjectCfg
    from tacex_uipc.sim import UipcIsaacCouplingCfg


@configclass
class TacExUipcRobotCfg(TacExRobotCfg):
    """Configuration for :class:`TacExUipcRobot`."""

    class_type: type = TacExUipcRobot

    uipc_objects: dict[str, UipcObjectCfg] = {}
    """UIPC objects that belong to the robot (e.g., gelpads), by name.

    They are created together with the robot and are accessible via :attr:`TacExUipcRobot.uipc_objects`.
    Prim paths are relative to the robot's prim path (e.g. ``"gsmini_gelpad_left"``); absolute paths (leading
    ``/``) are kept. For a :class:`UipcIsaacAttachmentsCfg` or :class:`UipcIsaacCarrierAttachmentsCfg` constraint,
    ``isaaclab_rigid_body_prim_path`` defaults to the robot's prim path. The carrier of the latter is created by the
    robot too.
    """

    reset_uipc_objects_on_write: bool = True
    """Teleport the attached UIPC objects whenever the joint positions or the root pose are written into the sim.

    This discards their deformation. Disable it if you write the robot state during contact (e.g. every step), and
    call :meth:`TacExUipcRobot.reset_uipc_objects` yourself instead.
    """

    coupling: UipcIsaacCouplingCfg | None = None
    """Two-way coupling: apply the forces of the attached UIPC objects to the robot. ``None`` (default) disables it.

    Needs the same time step in both simulations, see :class:`UipcIsaacCoupling`.
    """
