from .mesh_gen import MeshGenerator, TetMeshCfg, TriMeshCfg, VoxelTetMeshCfg
from .tri_mesh_cleanup import TriMeshCleanupCfg, clean_tri_mesh
from .tet_mesh_metrics import (
    INVERTED_TET_COLOR,
    QUALITY_COLOR_STOPS,
    TetMeshMetrics,
    compute_tet_mesh_metrics,
    edge_min_values,
    quality_colors,
    tet_quality,
)
from .tet_test_sim import INDENTERS, SCENARIOS, TetTestSim, TetTestSimCfg
from .spawn_from_msh import create_prim_for_tet_data, create_prim_for_uipc_scene_object
from .create_surf_triangle_vis_material import (
    add_barycentric_primvar,
    create_surf_tri_vis_material,
    assign_material_to_mesh_with_usd,
)
from .create_deformation_vis_material import (
    add_deform_primvar,
    create_deform_vis_material,
)
from .deformation_values import (
    COLORMAPS,
    DEFAULT_COLORMAP,
    OVER_RANGE_COLOR,
    colormap_colors,
    compute_residuals_and_magnitudes,
    create_ramp_image,
    normalize_deform_values,
)
from .elastic_field import ElasticState, StableNeoHookeanField
from .uipc_contact_info import ContactInfo
from .debug_draw import DebugDraw

import os

TACEX_UIPC_UTILS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
