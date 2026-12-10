from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from .calibration import CALIB_GELSIGHT

if TYPE_CHECKING:
    from .taxim_torch import TaximTorch


def Taxim(
    calib_folder: Path = CALIB_GELSIGHT,
    params: dict[str, dict[str, Any]] | None = None,
    device: str | None = None,
) -> TaximTorch:
    """
    Create a Taxim simulator.

    :param calib_folder: Path to the folder with the calibration files.
    :param params:       Simulator parameters. Values set in this dictionary override values set in params.json
                         in the calib_folder.
    :param device:       Torch device to use. If None, the device is chosen automatically.
    """
    import torch.cuda

    from .taxim_torch import TaximTorch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return TaximTorch(device=device, calib_folder=calib_folder, params=params)
