# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Isaac Lab's NIST Factory env with the GelSight Mini gripper and a selectable arm controller.

Presets (hydra): the assembly (e.g. ``presets=peg_insert_8mm``), the physics backend (``physics=newton_mjwarp``) and
the arm actions: Cartesian impedance control (default), ``impedance_variable`` or ``joint_pos`` (relative joint
positions, as in NIST).
"""

from __future__ import annotations

from isaaclab_newton.physics import NewtonCollisionPipelineCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab.cloner import grid_transforms
from isaaclab.managers import ObservationTermCfg, SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils.configclass import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_tasks.contrib.nist import mdp as nist_mdp
from isaaclab_tasks.contrib.nist.factory_env_cfg import FactoryEnvCfg, FactoryPhysicsCfg
from isaaclab_tasks.utils import preset

from tacex.controllers import CartesianImpedanceTrackerCfg

from .assets.robot_cfg import GSMINI_NEWTON_CFG, GSMINI_PHYSX_CFG
from .mdp import CartesianImpedanceActionCfg, last_action

_NIST_EE_BODY = "panda_fingertip_centered"
_EE_BODY = "TCP"
"""Centre between the two gelpads, same orientation as the NIST frame."""
_EMA_FACTOR = 0.125
"""Smoothing of the impedance actions, about 0.3 s at 25 Hz like 0.2 at the 15 Hz of the 2.x Factory task."""


_PHYSX_BUFFERS_16GB = {
    "gpu_collision_stack_size": 2**29,
    "gpu_max_rigid_contact_count": 2**21,
    "gpu_max_rigid_patch_count": 2**20,
}
"""PhysX buffer sizes which fit on a 16 GB GPU, the NIST ones do not."""


def _impedance_action(
    stiffness_range: float | None = None, stiffness_groups: tuple[tuple[int, ...], ...] = ((0, 1, 2), (3, 4, 5))
) -> CartesianImpedanceActionCfg:
    return CartesianImpedanceActionCfg(
        asset_name="robot",
        # the NIST robot is gravity compensated by the simulation
        tracker=CartesianImpedanceTrackerCfg(ee_body_name=_EE_BODY, gravity_compensation=False),
        stiffness_range=stiffness_range,
        stiffness_groups=stiffness_groups,
        ema_factor=_EMA_FACTOR,
    )


def _replace_ee_body(node) -> None:
    """Point every :class:`SceneEntityCfg` of the NIST end-effector body to the gelpad centre."""
    if isinstance(node, SceneEntityCfg):
        if node.body_names in (_NIST_EE_BODY, [_NIST_EE_BODY]):
            node.body_names = _EE_BODY
        return
    if isinstance(node, dict):
        children = node.values()
    elif isinstance(node, (list, tuple)):
        children = node
    elif hasattr(node, "__dataclass_fields__"):
        children = vars(node).values()
    else:
        return
    for child in children:
        _replace_ee_body(child)


def _observe_executed_actions(node) -> None:
    """Let every last action observation show the smoothed actions."""
    if isinstance(node, ObservationTermCfg):
        if node.func is nist_mdp.last_action:
            node.func = last_action
    elif hasattr(node, "__dataclass_fields__"):
        for child in vars(node).values():
            _observe_executed_actions(child)


def _scale_gpu_buffers(node, gpu_memory_gb: float) -> None:
    """Size the global GPU buffers of every PhysX and Newton config in the physics preset to the GPU memory.

    Only values which are still those of the NIST preset are changed, so explicit overrides stay. No buffer gets larger
    than in the NIST preset.
    """
    if isinstance(node, PhysxCfg):
        nist, at_16gb = FactoryPhysicsCfg().isaacsim_physx, _PHYSX_BUFFERS_16GB
    elif isinstance(node, NewtonCollisionPipelineCfg):
        nist = FactoryPhysicsCfg().newton_mjwarp.collision_cfg
        at_16gb = {name: getattr(nist, name) for name in ("max_triangle_pairs", "rigid_contact_max")}
    else:
        if hasattr(node, "__dataclass_fields__"):
            for child in vars(node).values():
                _scale_gpu_buffers(child, gpu_memory_gb)
        return
    for name, size in at_16gb.items():
        if getattr(node, name) == getattr(nist, name):
            setattr(node, name, min(getattr(nist, name), int(size * gpu_memory_gb / 16)))


@configclass
class AssemblyEnvCfg(FactoryEnvCfg):
    """NIST Factory env with the Franka with GelSight Mini gripper."""

    gpu_memory_gb: float = 16.0
    """GPU memory [GB] which the global physics buffers are sized for, e.g. ``env.gpu_memory_gb=24``.

    PhysX buffers grow and shrink with it, up to the NIST sizes. The Newton buffers only shrink, below 16 GB. Too small
    buffers overflow and drop contacts (see the warnings in the log); the number of envs they suffice for shrinks with
    them.
    """

    camera_eye: tuple[float, float, float] = (1.05, 0.10, 0.17)
    """Position of the viewer camera relative to env 0 [m]."""

    camera_lookat: tuple[float, float, float] = (0.509, 0.049, 0.085)
    """Point the viewer camera looks at, relative to env 0 [m]. The default gives pitch -8.9 deg, yaw -174.6 deg."""

    def __post_init__(self) -> None:
        super().__post_init__()

        for scene in vars(self.scene).values():
            if isinstance(scene, InteractiveSceneCfg):
                scene.robot = preset(
                    default=GSMINI_PHYSX_CFG,
                    isaacsim_physx=GSMINI_PHYSX_CFG,
                    physx=GSMINI_PHYSX_CFG,
                    newton_mjwarp=GSMINI_NEWTON_CFG,
                )
        _replace_ee_body(self.observations)
        _replace_ee_body(self.events)
        _observe_executed_actions(self.observations)

        self.actions.arm_action = preset(
            default=_impedance_action(),
            joint_pos=self.actions.arm_action,
            impedance=_impedance_action(),
            impedance_variable=_impedance_action(stiffness_range=3.0),
            impedance_anisotropic=_impedance_action(stiffness_range=3.0, stiffness_groups=((0, 1), (2,), (3, 4), (5,))),
        )

        # the NIST preset (pyramidal cone, impratio 1) cannot hold a grip, see docs/.../physics_backends.md
        solver = self.sim.physics.newton_mjwarp.solver_cfg
        solver.cone = "elliptic"
        solver.impratio = 10.0
        # 8 instead of the 16 of the NIST preset: the grasp (soft gelpads) is steadier and a step is faster, 4 or less
        # starts to drop parts, see scripts/experiments/newton_gelpad_compliance.py
        self.sim.physics.newton_mjwarp.num_substeps = 8

    def validate_config(self) -> None:
        # here and not in __post_init__, which runs before the command line overrides
        _scale_gpu_buffers(self.sim.physics, self.gpu_memory_gb)
        # the viewer takes world coordinates, and where env 0 is in the grid depends on the number of envs
        # so we move the eye and look-at point from "relative to env 0" to world coordinates
        # by adding env 0's position to it (one axis at a time)
        origin = grid_transforms(self.scene.num_envs, self.scene.env_spacing)[0][0].tolist()
        self.sim.default_visualizer_cfg = VisualizerCfg(
            eye=tuple(o + p for o, p in zip(origin, self.camera_eye)),
            lookat=tuple(o + p for o, p in zip(origin, self.camera_lookat)),
        )
