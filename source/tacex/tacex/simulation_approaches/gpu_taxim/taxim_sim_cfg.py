from dataclasses import MISSING
from typing import Literal

from isaaclab.utils import configclass

from ..gelsight_simulator_cfg import GelSightRandomizationCfg, GelSightSimulatorCfg
from .taxim_sim import TaximSimulator

"""Configuration for a tactile RGB simulation with Taxim."""


@configclass
class TaximRandomizationCfg(GelSightRandomizationCfg):
    """Per-env randomization of the Taxim simulation: the background image and, as ``(low, high)`` ranges, parameters
    of the gel deformation. ``None``: not randomized.

    Parameters of the other deformation model (``deform_model`` of ``taxim_parameters``) cannot be randomized.
    """

    background_dir: str | None = None
    """Folder with images (png, jpg, or npy in RGB order) of the sensor without contact. Each env gets a random one of
    them as background (takes precedence over ``TaximSimulatorCfg.background_img_path``); ``background_mode`` sets how
    contact is rendered on it. E.g. generated with ``scripts/tools/assets/generate_gelsight_backgrounds.py``."""

    contact_scale: tuple[float, float] | None = None
    """"gaussian": ``contact_scale``, uniform. E.g. (0.2, 0.5)."""

    blur_scale: tuple[float, float] | None = None
    """"gaussian": factor on all widths of the blur pyramid, log-uniform. E.g. (0.7, 1.5)."""

    sheet_length_mm: tuple[float, float] | None = None
    """"sheet": distance over which the deformation decays around a contact, log-uniform. E.g. (0.4, 1.0)."""


@configclass
class TaximSimulatorCfg(GelSightSimulatorCfg):
    """Config for Taxim simulation approach."""

    simulation_approach_class: type = TaximSimulator

    calib_folder_path: str = ""

    randomization: TaximRandomizationCfg | None = None
    """Per-env randomization of the background and the gel deformation, drawn anew when an env is reset. Requires the
    torch backend."""

    device: str = "cuda"

    background_img_path: str | None = None
    """Image (e.g. png, or npy with shape (height, width, 3)) of the sensor without contact, used as background.

    npy files have to be in RGB order, with values in [0, 1] or of dtype uint8.
    If `None`, the background of the calibration data is used.
    """

    background_mode: Literal["multiplicative", "additive"] = "multiplicative"
    """How contact is rendered on a custom background.

    "multiplicative" scales the intensity changes with the brightness of the new background relative to the calibration
    background, "additive" adds them unchanged.
    """

    with_shadow: bool = False

    tactile_img_res: tuple = (320, 240)
    """Resolution (width, height) of the Tactile Image.

    Can be different from the Sensor Camera.
    If this is the case, then height map from camera is up/down sampled.
    """

    gelpad_height: float = 0.0045
    """Used for computing indentation depth from height map"""

    # Asset Data
    gelpad_to_camera_min_distance: float = 0.024
    """Unused (only in commented-out code). The camera-to-gelpad distance is set by
    ``GelSightSensorCfg.gelpad_underside_to_camera_distance_m``."""

    taxim_parameters: dict | None = None
    """Parameters for the Taxim Simulation.

    If `None` then the parameters defined params.json inside the calib_folder_path are used.
    Otherwise, the parameters are overwritten with the values from the given dict.
    An example for the dict:
    {
        "simulator": {
            "initial_frame_sigma_rel": initial_frame_sigma_rel,
            "diff_threshold": diff_threshold,
            "frame_mixing_percentage": frame_mixing_percentage,
            "contact_scale": contact_scale,
            "deform_final_sigma_rel": deform_final_sigma_rel,
            "deform_pyramid_sigma_rel": deform_pyramid_sigma_rel,
            "shadow_step_rel": shadow_step_rel,
            "shadow_blur_sigma_rel": shadow_blur_sigma_rel,
            "shadow_attachment_kernel_size_rel": shadow_attachment_kernel_size_rel,
            "discretize_precision": discretize_precision,
            "fan_angle": fan_angle,
            "fan_precision": fan_precision,
            "height_precision": height_precision,
        },
        "sensor": {
            "pixmm": 0.0295,
            "num_bins": 125,
            "w": 640,
            "h": 480
        }
    }
    """
