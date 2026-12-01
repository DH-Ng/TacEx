from __future__ import annotations

from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.utils import configclass


@configclass
class UipcRobotCfg:
    """Config of :class:`UipcRobot`."""

    prim_path: str = "/World/Robot"
    """Prim path of the robot (single instance, no regex)."""

    usd_path: str = ""
    """USD of a fixed base robot: rigid bodies connected by revolute, prismatic and fixed joints. Its authored pose has
    to be the zero configuration of the joints."""

    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Position of the base in the world."""

    init_joint_pos: dict[str, float] = {}
    """Default joint positions by joint name (regex), others are 0 [rad or m]."""

    max_joint_velocity: dict[str, float] = {".*": 2.5}
    """Speed limit of the joint drives by joint name (regex) [rad/s or m/s]."""

    joint_strength_ratio: float = 100.0
    """Stiffness of the joint constraints (anchor and axis), relative to the mass of the connected bodies."""

    drive_strength_ratio: float = 100.0
    """Stiffness of the joint position drives, relative to the mass of the connected bodies. There is no force limit."""

    joint_stiffness: dict[str, float] = {}
    """Prismatic joints (regex) with a compliant drive of this stiffness [N/m], like the stiffness of an implicit
    PhysX actuator (without damping and effort limit). Their drives ignore :attr:`drive_strength_ratio`."""

    link_stiffness: float = 100.0
    """Stiffness of the affine bodies of the links [MPa]."""

    update_visuals: bool = True
    """Move the USD links in Isaac Sim (Fabric) after every UIPC step."""

    ik_controller_cfg: DifferentialIKControllerCfg = DifferentialIKControllerCfg(
        command_type="pose", use_relative_mode=False, ik_method="dls"
    )
    """Differential IK controller settings."""

    ik_body_name: str = "TCP"
    """Body whose frame is controlled by :meth:`UipcRobot.set_ee_pose_target`."""

    ik_joint_names: list[str] = ["panda_joint[1-7]"]
    """Joints (regex) driven by IK."""
