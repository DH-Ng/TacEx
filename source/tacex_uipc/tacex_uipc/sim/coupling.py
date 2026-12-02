"""Two-way coupling: applies the wrenches of attached UIPC objects to the Isaac bodies."""

from __future__ import annotations

import math
import numpy as np
import torch
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING

import omni.log
import omni.timeline
from pxr import PhysxSchema

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from .uipc_sim import UipcSim


@configclass
class UipcIsaacCouplingCfg:
    """Config of :class:`UipcIsaacCoupling`."""

    force_scale: float = 1.0
    """Factor on the applied forces and torques (1 = physical)."""

    smoothing: float = 0.3
    """Weight of the newest wrench in the exponential low-pass filter, in (0, 1]. 1 disables the filter. Lower values
    stabilize the coupling, but delay the force."""

    max_force: float = 50.0
    """Norm limit of the force per body [N]."""

    max_torque: float = 2.0
    """Norm limit of the torque per body [Nm]."""


def _require_external_forces_every_iteration(sim: sim_utils.SimulationContext):
    """Enables external forces in every PhysX solver iteration, which the coupling needs (see its docstring)."""
    if sim.cfg.physx.enable_external_forces_every_iteration:
        return
    prim = sim.stage.GetPrimAtPath(sim.cfg.physics_prim_path)
    if omni.timeline.get_timeline_interface().is_playing() or not prim.IsValid():
        omni.log.warn(
            "UIPC coupling: set `PhysxCfg.enable_external_forces_every_iteration=True` in the simulation config (or"
            " create the coupling before the simulation is started). Without it, the forces at rest are wrong, e.g. a"
            " gripper presses much harder than its drive."
        )
        return
    PhysxSchema.PhysxSceneAPI.Apply(prim).CreateEnableExternalForcesEveryIterationAttr().Set(True)
    sim.cfg.physx.enable_external_forces_every_iteration = True
    omni.log.info("UIPC coupling: enabled PhysX external forces in every solver iteration.")


class _HealthMonitor:
    """Warns, once per kind, about coupling settings which do not fit the scene."""

    window = 20  # number of steps in which oscillations are looked for
    min_flips = 12  # direction changes of the force within the window
    min_swing = 0.5  # mean change per step [N] ...
    min_relative_swing = 0.2  # ... and relative to the mean force

    def __init__(self, num: int):
        self.num = num
        self.warned: set[str] = set()
        self.reset()

    def reset(self):
        self.forces = [deque(maxlen=self.window) for _ in range(self.num)]

    def clipped(self, name: str, value: float, limit: float):
        self._warn(name, f"a wrench of {value:.3g} was limited to `{name}={limit:g}`. Raise it if this force is real.")

    def add(self, index: int, force: float):
        forces = self.forces[index]
        forces.append(force)
        if len(forces) == self.window and self.oscillates(np.array(forces)):
            self._warn(
                "oscillation",
                f"the force of attachment {index} oscillates. Lower `UipcIsaacCouplingCfg.smoothing` or use a smaller"
                " time step (see scripts/benchmarking/tune_coupling.py).",
            )

    @classmethod
    def oscillates(cls, forces: np.ndarray) -> bool:
        """Whether the force changes its direction in most steps, by a significant amount.

        Detects step-to-step oscillations only, not e.g. a body which bounces off a contact for many steps.
        """
        change = np.diff(forces)
        flips = int(np.sum(change[1:] * change[:-1] < 0.0))
        swing = float(np.abs(change).mean())
        return flips >= cls.min_flips and swing > max(cls.min_swing, cls.min_relative_swing * float(forces.mean()))

    def _warn(self, kind: str, message: str):
        if kind not in self.warned:
            self.warned.add(kind)
            omni.log.warn(f"UIPC coupling: {message}")


class UipcIsaacCoupling:
    """Applies the wrenches, which attached UIPC objects exert through their attachment, to the Isaac bodies.

    The coupling is explicit and staggered: the wrench of a UIPC step is applied in the following physics step, via the
    instantaneous wrench composer of the articulation. Hence, :meth:`Articulation.write_data_to_sim` has to be called
    before every physics step. Light bodies in stiff contact can oscillate, see :class:`UipcIsaacCouplingCfg`.

    PhysX has to apply external forces in every solver iteration
    (:attr:`isaaclab.sim.PhysxCfg.enable_external_forces_every_iteration`): otherwise it reports wrong velocities under
    the applied forces, and joint drives which hold against a contact come to rest at a wrong force. The coupling enables
    it if it is created before the simulation is started, and logs a warning if it is created later.

    The default config is meant to work without tuning. A warning is logged (once each) if a wrench is limited by
    :attr:`UipcIsaacCouplingCfg.max_force` or ``max_torque``, or if a force oscillates. To search for better settings,
    see ``scripts/benchmarking/tune_coupling.py``.

    One coupling handles any number of attachments, e.g. both gelpads of a gripper: each attachment gets its own
    wrench (see :attr:`wrenches`), applied to the body it is attached to. Wrenches of attachments to the same body are
    summed. The wrenches act on attached bodies only: free Isaac objects do not feel UIPC contacts.

    Only one coupling per articulation is supported (this is not checked): :meth:`step` resets the instantaneous wrench
    composer of the articulation before writing to it, so a second coupling would erase the wrenches of the first one.
    The reset also drops other instantaneous wrenches of this articulation which were set before the UIPC step. Wrenches
    set after the physics step (before :meth:`Articulation.write_data_to_sim`) and permanent wrenches are kept.
    """

    def __init__(self, uipc_sim: UipcSim, attachments: Sequence, cfg: UipcIsaacCouplingCfg | None = None):
        """Create the coupling. Call it before the UIPC sim is set up or at any later point.

        Args:
            uipc_sim: The UIPC simulation of the attached objects. Its time step has to match the physics time step.
            attachments: :class:`UipcIsaacAttachments` and/or :class:`UipcIsaacCarrierAttachments` of articulations.
            cfg: The configuration.
        """
        sim = sim_utils.SimulationContext.instance()
        physics_dt = sim.get_physics_dt()
        if not math.isclose(physics_dt, uipc_sim.cfg.dt, rel_tol=1e-6):
            raise ValueError(
                f"Two-way coupling needs the same time step in both simulations, got physics dt {physics_dt} and"
                f" UipcSimCfg.dt {uipc_sim.cfg.dt}."
            )
        _require_external_forces_every_iteration(sim)
        self.cfg = cfg if cfg is not None else UipcIsaacCouplingCfg()
        self.attachments = list(attachments)
        # filtered wrench (force, torque) per attachment, in the order of `attachments`, as applied to its body: world
        # frame, torque about the body's center of mass. Shape is (num_attachments, 6).
        self.wrenches = np.zeros((len(self.attachments), 6))
        self._health = _HealthMonitor(len(self.attachments))
        uipc_sim.add_post_step_callback(self.step)

    def reset(self):
        """Sets the filter state and the pending wrenches to zero, e.g. after the robot was teleported."""
        self.wrenches[:] = 0.0
        self._health.reset()
        for attachment in self.attachments:
            attachment.reset_reaction_wrench()
            if attachment.is_initialized:
                attachment.isaaclab_rigid_object.instantaneous_wrench_composer.reset()

    def step(self):
        """Computes the wrenches of the last UIPC step and sets them for the next physics step."""
        self._apply(self._update_wrenches())

    """
    Internal helpers.
    """

    def _update_wrenches(self) -> dict:
        """Updates :attr:`wrenches` and sums them per body, as ``{articulation: {body id: wrench}}``."""
        bodies = {}  # articulation -> {body id: wrench}
        for i, attachment in enumerate(self.attachments):
            if not attachment.is_initialized:
                continue
            wrench = self.cfg.force_scale * np.concatenate(attachment.compute_reaction_wrench())
            if not np.isfinite(wrench).all():
                wrench = np.zeros(6)
            self.wrenches[i] += self.cfg.smoothing * (wrench - self.wrenches[i])
            for part, limit in ((slice(0, 3), self.cfg.max_force), (slice(3, 6), self.cfg.max_torque)):
                norm = np.linalg.norm(self.wrenches[i, part])
                if norm > limit:
                    self.wrenches[i, part] *= limit / norm
                    self._health.clipped("max_force" if part.start == 0 else "max_torque", norm, limit)
            self._health.add(i, float(np.linalg.norm(self.wrenches[i, :3])))
            per_body = bodies.setdefault(attachment.isaaclab_rigid_object, {})
            body_id = self._body_id(attachment)
            per_body[body_id] = per_body.get(body_id, 0.0) + self.wrenches[i]
        return bodies

    @staticmethod
    def _body_id(attachment) -> int:
        return 0 if attachment.rigid_body_id is None else attachment.rigid_body_id[0]  # None: rigid object

    def _apply(self, bodies: dict):
        """Sets the wrenches (world frame, torque about the center of mass) via the instantaneous wrench composers."""
        for articulation, per_body in bodies.items():
            wrench = torch.tensor(np.stack(list(per_body.values())), dtype=torch.float32, device=articulation.device)
            composer = articulation.instantaneous_wrench_composer
            composer.reset()  # drop our wrench of a step without `write_data_to_sim`, refresh the link poses
            composer.add_forces_and_torques(
                forces=wrench[None, :, :3],
                torques=wrench[None, :, 3:],
                body_ids=torch.tensor(list(per_body), dtype=torch.int32, device=articulation.device),
                env_ids=torch.zeros(1, dtype=torch.int32, device=articulation.device),
                is_global=True,
            )
