# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
from __future__ import annotations

from isaaclab.utils.configclass import configclass

from ..workspace_limits import WorkspaceLimitsCfg


@configclass
class CartesianImpedanceTrackerCfg:
    """Configuration of :class:`CartesianImpedanceTracker`. Defaults are franky's, where franky has one."""

    joint_names: list[str] = ["panda_joint.*"]
    """Arm joints to control. Their actuators must have zero stiffness and damping.

    They also need armature (e.g. 0.1 kg m^2): without it, the light wrist joints oscillate at a 200 Hz torque loop.
    """

    ee_body_name: str = "TCP"
    """Body the controlled frame is attached to."""

    ee_offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Position of the controlled frame in the body frame [m]."""

    ee_offset_rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """Orientation (x, y, z, w) of the controlled frame in the body frame."""

    translational_stiffness: float = 500.0
    """Default stiffness of the translational axes [N/m]."""

    rotational_stiffness: float = 50.0
    """Default stiffness of the rotational axes [Nm/rad]."""

    translational_stiffness_limits: tuple[float, float] = (10.0, 3000.0)
    """Lower and upper limit of the stiffness of each translational axis [N/m], enforced in :meth:`set_gains`.

    The defaults are the limits of the Franka Cartesian impedance interface.
    """

    rotational_stiffness_limits: tuple[float, float] = (1.0, 300.0)
    """Lower and upper limit of the stiffness of each rotational axis [Nm/rad], enforced in :meth:`set_gains`."""

    translational_error_clip: float = 0.10
    """Per-axis limit of the position error [m]."""

    rotational_error_clip: float = 0.25
    """Per-axis limit of the orientation error [rad]."""

    max_torque_rate: float = 1000.0
    """Limit of the torque change [Nm/s]. Corresponds to franky's ``max_delta_tau`` of 1 Nm per 1 ms cycle."""

    gains_time_constant: float = 0.1
    """Time constant of the exponential smoothing of gain changes [s]."""

    nullspace_stiffness: float = 0.0
    """Joint stiffness towards the default joint positions in the nullspace [Nm/rad]. 0 disables it, as in franky."""

    gravity_compensation: bool = True
    """Add gravity torques, as the real robot does internally. Disable it if the robot has gravity disabled."""

    workspace_limits: WorkspaceLimitsCfg | None = None
    """Limits of the targets of :meth:`CartesianImpedanceTracker.set_target`, in the robot root frame.

    None: not limited.
    """
