from __future__ import annotations

import torch
from dataclasses import dataclass

from .tactile_output import TactileOutput


@dataclass
class GelSightSensorData:
    """Data container for a GelSight sensor."""

    output: dict[TactileOutput, torch.Tensor | dict[str, torch.Tensor]] = None
    """The sensor outputs, keyed by :class:`~tacex.TactileOutput` (see there for shapes).

    The members equal their strings, i.e. ``output["tactile_rgb"]`` works too. Contains the outputs listed in
    :attr:`GelSightSensorCfg.data_types`; ``height_map`` is always included. ``force_field`` is a dict of tensors.
    """
