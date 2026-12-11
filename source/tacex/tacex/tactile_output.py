"""Names of the GelSight sensor outputs and who produces them."""

from __future__ import annotations

from enum import StrEnum


class SimulatorSlot(StrEnum):
    """Simulator slots of the sensor, in the order in which they are simulated.

    A slot ``<slot>`` is configured with ``cfg.<slot>_sim_cfg``, its simulator is ``sensor.<slot>_simulator`` and the
    sensor calls the simulator's ``<slot>_simulation()``.
    """

    OPTICAL = "optical"
    MARKER_MOTION = "marker_motion"
    FORCE_FIELD = "force_field"
    CONTACT = "contact"


class TactileOutput(StrEnum):
    """Names of the sensor outputs, i.e. the valid entries of :attr:`GelSightSensorCfg.data_types`.

    Members are equal to their strings, so both can be used in the cfg and as keys of ``data.output``.

    Shapes are per env, i.e. without the leading ``num_envs`` dimension. ``(H, W)`` is the camera resolution for the
    camera outputs, and otherwise the image resolution of the simulation approach.
    """

    HEIGHT_MAP = "height_map"
    """(H, W) camera resolution. Depth relative to the undeformed gel surface in mm, negative where indented.

    Its raw geometry from the sensor camera and used as input for e.g. Taxim simulator.
    """

    CAMERA_DEPTH = "camera_depth"
    """(H, W, 1) uint8. Depth image of the sensor camera, normalized to its clipping range."""

    CAMERA_RGB = "camera_rgb"
    """(H, W, 3) in [0, 255]. The camera renders rgb in addition to ``sensor_camera_cfg.data_types``."""

    TACTILE_RGB = "tactile_rgb"
    """(H, W, 3) in [0, 1]. Simulated tactile image. Requires ``optical_sim_cfg``."""

    MARKER_MOTION = "marker_motion"
    """(2, num_markers, 2): [initial, current] marker positions as (x, y) pixels. Requires ``marker_motion_sim_cfg``."""

    MARKER_MOTION_IMAGE = "marker_motion_image"
    """(H, W, 3) in [0, 1]. Current markers as dots on ``tactile_rgb`` (on white without it),
    see :attr:`GelMarkerCfg.image`. Requires ``marker_motion``."""

    FORCE_FIELD = "force_field"
    """Dict of per point tensors on the gelpad surface, keys and shapes from the simulator (TacSL: ``points_pos_w``
    (P, 3), ``penetration_depth`` (P,), ``normal_force`` (P,), ``shear_force`` (P, 2)). Requires
    ``force_field_sim_cfg``."""

    FORCE_FIELD_IMAGE = "force_field_image"
    """(H, W, 3) in [0, 1]. Image of the force field. Requires ``force_field_sim_cfg``."""

    MARKER_FORCE = "marker_force"
    """(num_markers, 3): shear x (right) and y (down) in the camera image, normal in [0, 1]. Requires
    ``force_field_sim_cfg`` with marker positions."""

    CONTACT_DEPTH = "contact_depth"
    """(H, W) camera resolution (tactile image resolution with ``surface_model_path``).
    Depth of the contacts in mm (always positive), 0 elsewhere. Requires ``contact_sim_cfg``.

    Models what a contact detector measures.
    For example, on real sensor estimated with 2.5D surface reconstruction.

    Processing options: Threshold, and optionally noise, gain, shifts, gel offset and dropout.
    """

    CONTACT_MASK = "contact_mask"
    """Shape of ``contact_depth``. 1 in contact, 0 elsewhere. Requires ``contact_sim_cfg``."""


SIMULATED_OUTPUTS: dict[TactileOutput, SimulatorSlot] = {
    TactileOutput.TACTILE_RGB: SimulatorSlot.OPTICAL,
    TactileOutput.MARKER_MOTION: SimulatorSlot.MARKER_MOTION,
    TactileOutput.FORCE_FIELD: SimulatorSlot.FORCE_FIELD,
    TactileOutput.FORCE_FIELD_IMAGE: SimulatorSlot.FORCE_FIELD,
    TactileOutput.MARKER_FORCE: SimulatorSlot.FORCE_FIELD,
    TactileOutput.CONTACT_DEPTH: SimulatorSlot.CONTACT,
    TactileOutput.CONTACT_MASK: SimulatorSlot.CONTACT,
}
"""Outputs produced by a simulator.

The others come from the sensor camera, except ``marker_motion_image``, which the sensor renders from ``marker_motion``.
"""
