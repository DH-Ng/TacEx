from isaaclab.utils import configclass

from ..gelsight_simulator_cfg import GelSightRandomizationCfg, GelSightSimulatorCfg
from .contact_sim import ContactSimulator


@configclass
class ContactRandomizationCfg(GelSightRandomizationCfg):
    """Ranges (low, high) of the detector parameters, drawn per env on reset. None leaves a parameter as it is.

    Shift, rotation and zoom model mounting and calibration errors: they move the contacts relative to the object.
    """

    gel_offset_mm: tuple[float, float] | None = None
    """Error of the gel surface position along the viewing direction, e.g. due to wear, swelling or mounting tolerances:
    added to the depth of all pixels in which the object is beyond the nominal gel surface. Negative: the real surface
    is closer to the camera (e.g. a worn, thinner gel), contacts are shallower and weak ones vanish. Positive: contacts
    are deeper. It cannot add contacts in front of the nominal surface, as the height map ends there. Not supported with
    :attr:`ContactSimulatorCfg.surface_model_path`.
    """
    threshold_mm: tuple[float, float] | None = None
    """Contact threshold (replaces :attr:`ContactSimulatorCfg.threshold_mm`)."""
    gain: tuple[float, float] | None = None
    """Scale of the measured depth."""
    shift_x_px: tuple[float, float] | None = None
    """Shift of the maps along the image width."""
    shift_y_px: tuple[float, float] | None = None
    """Shift of the maps along the image height."""
    rotation_deg: tuple[float, float] | None = None
    """In-plane rotation of the maps."""
    scale: tuple[float, float] | None = None
    """Zoom of the maps."""


@configclass
class ContactSimulatorCfg(GelSightSimulatorCfg):
    """Contact depth maps and contact masks from the height map of the sensor camera, or estimated from the tactile
    image."""

    simulation_approach_class: type = ContactSimulator

    surface_model_path: str | None = None
    """State dict of a surface reconstruction network (``.pth``, e.g. of ``scripts/surface_reconstruction``).

    If set, the contacts are estimated from ``tactile_rgb`` with this network, like on the real sensor, instead of
    being taken from the height map. Requires the ``gelsight`` package of gsrobotics, an optical simulator and
    ``tactile_rgb`` in ``data_types``. It is much slower.
    """
    surface_batch_size: int = 32
    """Number of envs reconstructed at once with :attr:`surface_model_path`. Larger needs more GPU memory."""

    threshold_mm: float = 0.15
    """Depth above which a pixel is in contact."""
    noise_std_mm: float = 0.0
    """Standard deviation of the depth noise, per pixel and update. Does not change which pixels are in contact."""
    dropout_prob: float = 0.0
    """Probability per env and update that no contact is detected at all."""

    debug_vis_max_depth_mm: float = 2.5
    """Contact depth shown as white in the debug visualization."""

    randomization: ContactRandomizationCfg | None = None
