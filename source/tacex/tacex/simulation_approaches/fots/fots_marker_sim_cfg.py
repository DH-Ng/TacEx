from dataclasses import MISSING

from isaaclab.utils import configclass

from ..gelsight_simulator_cfg import GelSightSimulatorCfg

from .fots_marker_sim import FOTSMarkerSimulator

"""Configuration for a tactile RGB simulation with Taxim."""


@configclass
class FOTSMarkerSimulatorCfg(GelSightSimulatorCfg):
    simulation_approach_class: type = FOTSMarkerSimulator

    calib_folder_path: str = ""

    device: str = None

    with_shadow: bool = False

    tactile_img_res: tuple = (240, 320)
    """Resolution of the Tactile Image.

    Can be different from the Sensor Camera.
    If this is the case, then height map from camera is going to be up/down sampled.
    """

    lamb: list[float] = [0.00125, 0.00021, 0.00038]
    """Decay of the marker motion with the squared distance in pixels: [dilation, shear, twist].

    The defaults are the values which the FOTS paper fitted for a DIGIT sensor: calibrate them for yours.
    """

    dilate_scale: float = 0.001
    """Gain of the marker dilation under normal load, see ``MarkerMotion``."""

    # experimental params
    ball_radius = 4.70 / 2  # mm
    mm_to_pixel = 19.58  # units = pix/mm

    # optical simulation params
    pyramid_kernel_size: list[int] = []
    kernel_size: int = 0

    @configclass
    class MarkerParams:
        """Dimensions here are in mm (we assume that the world units are meters)"""

        num_markers_col: int = 11
        num_markers_row: int = 9
        num_markers: int = 99
        x0: float = 15.0
        y0: float = 26.0
        dx: float = 26.0
        dy: float = 29.0

    marker_params: MarkerParams = MarkerParams()

    init_marker_pos: tuple = ([[]], [[]])
    """Initial Marker positions.

    Tuple (xx_init pos, yy_init pos):
    - xx_init = initial position of each marker along the "height" of the tactile img (top-down)
        -> for each marker the initial x pos. Shape: (num_markers_row, num_marker_column)
    - yy_init = initial position of each marker along the "width" of the tactile img (left-right)
        -> for each marker the initial y pos. Shape: (num_markers_row, num_marker_column)
    """
    # gelpad_height: float = MISSING
    # """Used for computing indentation depth from height map"""

    # #### Camera Data
    # gelpad_to_camera_min_distance: float = MISSING
    # """Min distance of camera to the gelpad.
    # Used for computing the indentation depth out of the
    # camera height map.
    # """

    shear_max: float = 10.0
    """Largest shear displacement of the markers in pixels of the tactile image (length of the vector)."""

    gel_deformation: bool = True
    """Smooth the height map with Taxim's gel deformation before the markers are computed.

    If False, contact area and dilation heights come from the object's height map as it is, as in eq. 11 of the FOTS
    paper. Much faster with many environments, but the contact area and therefore the markers differ somewhat.
    """

    deformation_res: tuple[int, int] | None = None
    """(width, height) at which the gel deformation is computed, the result being scaled back to ``tactile_img_res``.

    None computes it at ``tactile_img_res``. (80, 60) is many times faster with many environments and moves the markers
    by a few pixels at most differently. No effect if ``gel_deformation`` is False.
    """

    shear_source: str = "contact_point"
    """Where shear comes from, with a contact object:

    * ``"contact_point"``: how far the object surface at the contact slid. A rolling ball causes none.
    * ``"object_origin"``: the FOTS paper (arXiv 2404.19217, eq. 12 and 13): translation of the object's origin projected
      onto the gel, which is also the point around which shear and twist fall off. A rolling ball shears too.
    """

    contact_object_prim_path_expr: str | None = None
    """Prim path expression of the object touching the gelpad, e.g. ``{ENV_REGEX_NS}/object``.

    Its motion relative to the sensor gives the twist (rotation about the z axis of the sensor prim, the normal of the
    gel) and the shear, see ``shear_source``.
    The object and the sensor prim have to be rigid bodies, and the sensor camera a child of the sensor prim.
    If None, there is no twist, and the shear is how far the contact centre moved in the image.
    """
