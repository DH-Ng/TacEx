"""Base class for optical simulation approaches.

This class defines an interface for simulating the optical response of GelSight tactile sensors.
Each simulation method class should inherit from this class and implement the abstract methods.
"""

from __future__ import annotations

import re
import math
import torch
from abc import ABC, abstractmethod
from dataclasses import fields
from typing import TYPE_CHECKING

from ..tactile_output import TactileOutput
from ..utils.debug_vis import marker_motion_image

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..gelsight_sensor import GelSightSensor
    from ..simulation_approaches.gelsight_simulator_cfg import GelSightSimulatorCfg


class GelSightSimulator(ABC):
    """Base class for implementing an optical simulation approach.

    Output buffers: the sensor owns the output tensors. After :meth:`_initialize_impl`, it asks the simulator for the
    per-env shape of each output it produces (:meth:`get_output_shape`), allocates the buffer on its own device and
    hands it over with :meth:`set_output_buffer`. The simulation methods write into these buffers in place (computing
    on the simulator's device and moving the result to the buffer's device), so nothing is copied by the sensor.
    :meth:`reset` writes the no-contact state into the reset envs' rows.

    Randomization: a subclass lists the parameters it can randomize in :attr:`RANDOMIZABLE`, calls
    :meth:`_init_randomization` in :meth:`_initialize_impl` and :meth:`randomize` in :meth:`reset`, and uses the values
    of :attr:`randomized_parameters` in its simulation. The ranges are set with ``cfg.randomization``.
    """

    RANDOMIZABLE: dict[str, str] = {}
    """Randomizable parameters: name (field of the approach's randomization cfg) -> distribution, ``"uniform"`` or
    ``"log_uniform"`` (for scales and lengths: halving and doubling are equally likely)."""

    def __init__(self, sensor: GelSightSensor, cfg: GelSightSimulatorCfg):
        self.cfg = cfg
        self.sensor = sensor

        self._output_buffers: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {}
        """Output buffers owned by the sensor, by data type (``tactile_rgb``, ``marker_motion``, ``force_field``,
        ``force_field_image``)."""

        if self.cfg.device is None:
            # use same device as simulation
            self._device = self.sensor.device
        else:
            self._device = self.cfg.device

        if getattr(cfg, "randomization", None) is not None and not self.RANDOMIZABLE:
            raise ValueError(f"{self.__class__.__name__} does not support randomization.")

        self.randomized_parameters: dict[str, torch.Tensor] = {}
        """Current values of the randomized parameters, one per env: name -> (num_envs,) tensor. For choices (see
        :meth:`_init_randomization`) the index of the chosen option.

        They can be read, e.g. as privileged observations, or overwritten in place; the next simulation step uses them.
        """
        self._randomization_ranges: dict[str, tuple[float, float]] = {}
        self._randomization_choices: dict[str, int] = {}

        # self._num_envs = self.sensor._num_envs

        # self._initialize_impl()

    def _resolve_env_regex_ns(self, expr: str | None) -> str | None:
        """Replaces ``{ENV_REGEX_NS}`` (not resolved by the scene inside simulator cfgs) using the sensor prim path."""
        if expr is None or "{ENV_REGEX_NS}" not in expr:
            return expr
        # the env wildcard is 'env_.*' or, in paths filled in by the InteractiveScene, 'env_[^/]+'
        match = re.match(r"^(.*?/env_(?:\.\*|\[\^/\]\+))", self.sensor.cfg.prim_path)
        if match is None:
            raise ValueError(
                f"Cannot resolve '{{ENV_REGEX_NS}}' in '{expr}': the sensor prim path '{self.sensor.cfg.prim_path}'"
                " contains no 'env_[^/]+' or 'env_.*'. Use the full prim path expression instead."
            )
        return expr.format(ENV_REGEX_NS=match.group(1))

    @abstractmethod
    def _initialize_impl(self):
        raise NotImplementedError

    """
    Output buffers.
    """

    def get_output_shape(self, data_type: str) -> tuple[int, ...] | dict[str, tuple[int, ...]]:
        """Per-env shape (without the num_envs dimension) of an output this simulator produces.

        Called by the sensor after :meth:`_initialize_impl`, to allocate the buffer passed to :meth:`set_output_buffer`.

        Args:
            data_type: ``tactile_rgb`` -> (height, width, 3); ``marker_motion`` -> (2, num_markers, 2);
                ``force_field`` -> dict of per-env shapes, one tensor per key; ``force_field_image`` ->
                (height, width, 3); ``marker_force`` -> (num_markers, 3).
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not produce the output [{data_type}].")

    def set_output_buffer(self, data_type: str, buffer: torch.Tensor | dict[str, torch.Tensor]):
        """Hands over the sensor-owned output buffer for ``data_type`` (first dim = num_envs).

        The simulator writes into it in place and must not replace it.
        """
        self._output_buffers[data_type] = buffer

    """
    Simulation. Each method writes into its output buffer in place (all envs) and returns None.
    """

    # @abstractmethod
    def optical_simulation(self) -> None:
        """Simulates the optical output of a Tactile sensor into the ``tactile_rgb`` buffer
        (num_envs, height, width, 3)."""
        raise NotImplementedError

    def no_contact_images(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The ``tactile_rgb`` images without contact of an optical simulation.

        Returns:
            The K distinct images (K, height, width, 3) and the index (num_envs,) of each env's image.
        """
        raise NotImplementedError(f"{self.__class__.__name__} does not provide its no-contact images.")

    # @abstractmethod
    def marker_motion_simulation(self) -> None:
        """Simulates the marker motion of a Tactile sensor into the ``marker_motion`` buffer
        (num_envs, 2, num_markers, 2): dim 1 = initial/current, last dim = marker position."""
        raise NotImplementedError

    # @abstractmethod
    def force_field_simulation(self) -> None:
        """Simulates per-point contact forces on the gelpad surface into the ``force_field`` buffer
        (dict of tensors, first dim = num_envs, keys and shapes from :meth:`get_output_shape`) and/or its image into
        the ``force_field_image`` buffer (num_envs, height, width, 3), values in [0, 1], and/or per marker forces into
        the ``marker_force`` buffer (num_envs, num_markers, 3). Only the requested outputs have a buffer."""
        raise NotImplementedError

    # @abstractmethod
    def contact_simulation(self) -> None:
        """Simulates the contact outputs into the ``contact_depth`` and/or ``contact_mask`` buffers
        (num_envs, height, width). Only the requested outputs have a buffer."""
        raise NotImplementedError

    # @abstractmethod make it optional, in case another method is used for computing indentation depth
    def compute_indentation_depth(self):
        """Computes how deep the indenter is pressed into the gelpad"""
        raise NotImplementedError

    @abstractmethod
    def reset(self, env_ids: Sequence[int] | None = None):
        """Resets the internal state of the simulator for the given environments and writes the no-contact state
        into the ``env_ids`` rows of its output buffers (e.g. the tactile image of an undeformed gel, the initial
        marker positions, zero forces).

        Args:
            env_ids: Environment indices to reset. If None, all environments are reset.

        Note:
            Only the state and output rows of ``env_ids`` may be modified. The sensor does not re-simulate on reset: the
            rows are kept until the env's next sensor update.
        """
        raise NotImplementedError

    """
    Randomization.
    """

    def _init_randomization(self, num_envs: int, choices: dict[str, tuple[str, int]] | None = None):
        """Reads the ranges of ``cfg.randomization`` and draws the first values of all envs.

        Call it in :meth:`_initialize_impl`.

        Args:
            num_envs: Number of environments.
            choices: Randomizations which pick one of several options instead of a value from a range, e.g. one of
                several images: cfg field -> (parameter name, number of options). The subclass loads the options. Each
                env gets a random index in :attr:`randomized_parameters` under the parameter name.
        """
        choices = choices or {}
        self._randomization_ranges = {}
        self._randomization_choices = {}
        self.randomized_parameters = {}
        for name, num_options in choices.values():
            if num_options < 1:
                raise ValueError(f"No options to choose '{name}' from.")
            self._randomization_choices[name] = num_options
            self.randomized_parameters[name] = torch.zeros(num_envs, dtype=torch.long, device=self._device)
        randomization = getattr(self.cfg, "randomization", None)
        if randomization is None:
            return
        for field in fields(randomization):
            value = getattr(randomization, field.name)
            if value is None or field.name in choices:
                continue
            if field.name not in self.RANDOMIZABLE:
                raise ValueError(f"{self.__class__.__name__} cannot randomize '{field.name}'.")
            low, high = (float(v) for v in value)
            if low > high or (self.RANDOMIZABLE[field.name] == "log_uniform" and low <= 0):
                raise ValueError(f"Invalid randomization range of '{field.name}': {value}.")
            self._randomization_ranges[field.name] = (low, high)
            self.randomized_parameters[field.name] = torch.empty(num_envs, device=self._device)
        self.randomize()

    def randomize(self, env_ids: Sequence[int] | None = None):
        """Draws new values of the randomized parameters for the given envs.

        Random numbers come from torch's global generator, i.e. they are reproducible with ``torch.manual_seed``.

        Args:
            env_ids: Environment indices. If None, all environments.
        """
        for name, values in self.randomized_parameters.items():
            if env_ids is None:
                index, num = slice(None), len(values)
            else:
                index = torch.as_tensor(env_ids, device=values.device)
                num = len(values[index])
            if name in self._randomization_choices:
                values[index] = torch.randint(self._randomization_choices[name], (num,), device=values.device)
                continue
            low, high = self._randomization_ranges[name]
            samples = torch.rand(num, device=values.device)
            if self.RANDOMIZABLE[name] == "log_uniform":
                values[index] = torch.exp(math.log(low) + samples * (math.log(high) - math.log(low)))
            else:
                values[index] = low + samples * (high - low)

    """
    Debug visualization
    """

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Set debug visualization into visualization objects.

        This function is responsible for creating the visualization objects if they don't exist
        and input ``debug_vis`` is True. If the visualization objects exist, the function should
        set their visibility into the stage.

        Images are shown in the debug window of the sensor, which the sensor itself opens and closes.
        """

    def _update_marker_debug_window(self, name: str):
        """Shows the marker dots and arrows of ``marker_motion``, on top of ``tactile_rgb`` if that is simulated too."""

        def get_image(env_id: int):
            output = self.sensor.data.output
            tactile_rgb = (
                output[TactileOutput.TACTILE_RGB][env_id]
                if TactileOutput.TACTILE_RGB in self.sensor.cfg.data_types
                else None
            )
            return marker_motion_image(
                output[TactileOutput.MARKER_MOTION][env_id],
                self.cfg.tactile_img_res,
                tactile_rgb,
                dot_positions=self.sensor.marker_positions[env_id],
            )

        self.sensor._debug_window.update(self.sensor.prim_view, name, get_image, ("debug_marker_motion",))

    def _debug_vis_callback(self, event):
        """Callback for debug visualization.

        This function calls the visualization objects and sets the data to visualize into them.
        """
        raise NotImplementedError(f"Debug visualization is not implemented for {self.__class__.__name__}.")

    """
    Internal simulation callbacks.
    """
