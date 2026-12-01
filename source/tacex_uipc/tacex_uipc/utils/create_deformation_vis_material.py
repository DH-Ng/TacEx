"""Material which shows a per-vertex (or per-face) value of a mesh as color.

Tip: Node id names can differ depending on your application. To find out what node ids you have, use this::

    from pxr import Sdr
    print("\\n".join(sorted(Sdr.Registry().GetNodeNames())))

The computation of the shown quantities is in :mod:`~tacex_uipc.utils.elastic_field` and
:mod:`~tacex_uipc.utils.deformation_values`.
"""

from __future__ import annotations

from isaaclab.sim.utils import bind_visual_material

import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdShade

from .create_surf_triangle_vis_material import create_edge_mask_nodes
from .deformation_values import (  # noqa: F401 (re-exported)
    COLORMAPS,
    DEFAULT_COLORMAP,
    OVER_RANGE_COLOR,
    colormap_colors,
    compute_residuals_and_magnitudes,
    create_ramp_image,
    kabsch_rigid_transform,
    normalize_deform_values,
)
from .elastic_field import ElasticState, StableNeoHookeanField  # noqa: F401 (re-exported)


def add_deform_primvar(gprim: UsdGeom.Mesh, primvar_name="deformValue", interpolation=UsdGeom.Tokens.vertex):
    """Adds the float primvar which holds the shown values, e.g. displacement or strain.

    The primvar should be updated each frame.

    Args:
        gprim: The mesh.
        primvar_name: Name of the primvar.
        interpolation: ``vertex`` (one value per vertex) or ``uniform`` (one value per face).
    """
    attribute = gprim.GetPointsAttr() if interpolation == UsdGeom.Tokens.vertex else gprim.GetFaceVertexCountsAttr()
    elements = attribute.Get()
    if elements is None:
        print(f"Mesh {gprim.GetPath()} has no geometry; cannot add the primvar '{primvar_name}'.")
        return None

    primvar = UsdGeom.PrimvarsAPI(gprim).CreatePrimvar(primvar_name, Sdf.ValueTypeNames.FloatArray, interpolation)
    primvar.SetInterpolation(interpolation)
    primvar.Set([0.0] * len(elements))
    return primvar


def create_deform_vis_material(
    mat_path="/World/Materials/DeformationVisMat",
    primvar_name="deformValue",
    ramp_img_path=None,
    colormap: str = DEFAULT_COLORMAP,
    unlit: bool = True,
    over_range_color: tuple[float, float, float] | None = OVER_RANGE_COLOR,
    edge_primvar_name: str | None = None,
    edge_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    edge_width: float = 0.03,
    emission_luminance: float = 300.0,
):
    """Creates a material that colors a mesh with a float primvar.

    The primvar value is used as texture coordinate into a color ramp (0 = start, 1 = end of the color map). Values
    have to be normalized before writing the primvar (see :func:`normalize_deform_values`).

    Args:
        mat_path: Prim path of the material.
        primvar_name: Primvar with the normalized values.
        ramp_img_path: Own color ramp image (horizontal gradient). If None, the image of ``colormap`` is generated.
        colormap: Name of a color map in :data:`COLORMAPS`.
        unlit: Show the colors independent of the lighting, so that equal values look equal everywhere.
        over_range_color: Color of values above 1 (write them with ``clip_max > 1``). None: clamp to the end.
        edge_primvar_name: If given, the triangle edges are drawn as well. Needs the barycentric primvar of
            :func:`~tacex_uipc.utils.add_barycentric_primvar` with this name.
        edge_color: Color of the edges.
        edge_width: Width of the edges in barycentric coordinates.
        emission_luminance: Brightness of the unlit colors. 300 matches the color map best with the default tone
            mapping of the renderer, which still dims the brightest colors.
    """
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("No USD stage available. Open a stage in Isaac Sim first.")
    if ramp_img_path is None:
        ramp_img_path = create_ramp_image(colormap=colormap)

    material = UsdShade.Material.Define(stage, mat_path)

    def shader(name: str, node: str) -> UsdShade.Shader:
        prim = UsdShade.Shader.Define(stage, f"{mat_path}/{name}")
        prim.CreateIdAttr(node)
        return prim

    def connect(target, name, type_name, source, output="out"):
        target.CreateInput(name, type_name).ConnectToSource(source.ConnectableAPI(), output)

    # Read values of the primvar
    primvar_reader = shader("PrimvarReader_float", "ND_UsdPrimvarReader_float")
    primvar_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(primvar_name)

    # Build texcoord vec2 from scalar (s,0)
    make_uv = shader("MakeUV", "ND_combine2_vector2")
    connect(make_uv, "in1", Sdf.ValueTypeNames.Float, primvar_reader, "result")
    make_uv.CreateInput("in2", Sdf.ValueTypeNames.Float).Set(0.5)

    # Image texture node (UsdUVTexture) for mapping the value to a color. Values outside of [0, 1] are clamped.
    ramp = shader("RampTex", "ND_UsdUVTexture")
    ramp.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(ramp_img_path))
    connect(ramp, "st", Sdf.ValueTypeNames.Float2, make_uv)
    ramp.CreateInput("wrapS", Sdf.ValueTypeNames.String).Set("clamp")
    ramp.CreateInput("wrapT", Sdf.ValueTypeNames.String).Set("clamp")
    color, color_output = ramp, "rgb"

    if over_range_color is not None:
        over = shader("OverRange", "ND_ifgreater_color3")  # value1 > value2 ? in1 : in2
        connect(over, "value1", Sdf.ValueTypeNames.Float, primvar_reader, "result")
        over.CreateInput("value2", Sdf.ValueTypeNames.Float).Set(1.0 + 1e-4)
        over.CreateInput("in1", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*over_range_color))
        connect(over, "in2", Sdf.ValueTypeNames.Color3f, color, color_output)
        color, color_output = over, "out"

    if edge_primvar_name is not None:
        mask = create_edge_mask_nodes(stage, mat_path, edge_primvar_name, edge_width)
        edges = shader("Edges", "ND_mix_color3")
        edges.CreateInput("fg", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*edge_color))
        connect(edges, "bg", Sdf.ValueTypeNames.Color3f, color, color_output)
        connect(edges, "mix", Sdf.ValueTypeNames.Float, mask)
        color, color_output = edges, "out"

    # PBR surface -> USD preview surface won't work with standalone IsaacLab script
    surface = shader("SurfaceShader", "ND_open_pbr_surface_surfaceshader")
    surface.CreateInput("base_metalness", Sdf.ValueTypeNames.Float).Set(0.0)
    if unlit:
        # only emission: black base without reflections (``ND_surface_unlit`` is not rendered by RTX)
        surface.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        surface.CreateInput("specular_weight", Sdf.ValueTypeNames.Float).Set(0.0)
        connect(surface, "emission_color", Sdf.ValueTypeNames.Color3f, color, color_output)
        surface.CreateInput("emission_luminance", Sdf.ValueTypeNames.Float).Set(emission_luminance)
    else:
        connect(surface, "base_color", Sdf.ValueTypeNames.Color3f, color, color_output)
        surface.CreateInput("base_diffuse_roughness", Sdf.ValueTypeNames.Float).Set(0.6)

    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "out")

    return material


def assign_material_to_mesh_with_usd(gprim: UsdGeom.Mesh, material=None):
    """Binds the given material to the mesh via the IsaacLab MaterialBind API.
    If materials is None, then a deformation vis material will be created and then attached to the mesh.

    Note:
    The USD/IsaacLab API will not work properly with usdrt.
    To assign material we need to use usdrt api -> https://docs.omniverse.nvidia.com/kit/docs/usdrt/latest/docs/usd_fabric_usdrt.html#id12

    Reason:
    With standard usd-material binding the transformation of the xform will be set to be equal
    to the initial USD xform transformation and then its overwriting the usdrt xform transformation
    """
    # Create material if not provided
    if material is None:
        material = create_deform_vis_material()

    bind_visual_material(gprim.GetPath(), material.GetPath(), omni.usd.get_context().get_stage())

    print(f"Assigned material to {gprim.GetPath()}")
