# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""The Isaac Lab Factory parts, mounted on a 150 mm plate with a 25 mm screw grid.

These are the parts of the real setup. The fixed part is screwed to the centre of the plate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass

from isaaclab_tasks.contrib.nist import factory_assets_cfg as nist_assets
from isaaclab_tasks.contrib.nist.utils.pose_offset import Offset

from tacex_assets import TACEX_ASSETS_DATA_DIR

if TYPE_CHECKING:
    from pxr import Usd

TABLE_HEIGHT = -0.01
"""Surface of the table relative to the robot base, as in the real setup."""
PLATE_THICKNESS = 0.0127
HOLE_FLANGE_THICKNESS = 0.003
"""The origin of the hole block is on top of its mounting flange, at the bottom of the bore."""

HOLE_TIP = Offset(pos=(0.0, 0.0, 0.025))
"""Top of the hole, relative to its origin."""


def _draw_flat_shaded(mesh_prim: Usd.Prim) -> None:
    """Draw a copy of the collision mesh which has its own vertices per face, and hide the collision mesh.

    The Newton viewer averages the normals of the faces which share a vertex, which smears the sharp edges of these
    meshes. The copy does not collide, so the collision mesh stays as authored.
    """
    # pxr must not be loaded before Kit starts
    from pxr import UsdGeom, UsdShade

    source = UsdGeom.Mesh(mesh_prim)
    counts = source.GetFaceVertexCountsAttr().Get()
    indices = source.GetFaceVertexIndicesAttr().Get()
    points = source.GetPointsAttr().Get()

    path = mesh_prim.GetPath().GetParentPath().AppendChild(f"{mesh_prim.GetName()}_flat")
    copy = UsdGeom.Mesh.Define(mesh_prim.GetStage(), path)
    copy.CreatePointsAttr([points[i] for i in indices])
    copy.CreateFaceVertexCountsAttr(counts)
    copy.CreateFaceVertexIndicesAttr(list(range(len(indices))))
    copy.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    copy.AddTransformOp().Set(source.GetLocalTransformation())
    material = UsdShade.MaterialBindingAPI(mesh_prim).GetDirectBinding().GetMaterial()
    if material:
        UsdShade.MaterialBindingAPI.Apply(copy.GetPrim()).Bind(material)

    source.CreatePurposeAttr(UsdGeom.Tokens.guide)


@sim_utils.clone
def spawn_as_rigid_body(prim_path: str, cfg: sim_utils.UsdFileCfg, translation=None, orientation=None, **kwargs):
    """Spawn a Factory USD without its articulation, and without the joint which fixes the hole to the world.

    The assets are authored as articulations. Here they are rigid bodies like the NIST parts of the base env.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab.sim.spawners.from_files import spawn_from_usd

    prim = spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    for child in list(Usd.PrimRange(prim)):
        if child.IsA(UsdPhysics.FixedJoint):
            child.SetActive(False)
        elif child.HasAPI(UsdPhysics.ArticulationRootAPI):
            child.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.CollisionAPI):
            _draw_flat_shaded(child)
    return prim


def _factory_asset(cfg: RigidObjectCfg, usd_file: str) -> RigidObjectCfg:
    """``cfg`` of the NIST part, with its physics properties, spawning the Factory part instead."""
    spawn = cfg.spawn.replace(usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Factory/{usd_file}", func=spawn_as_rigid_body)
    return cfg.replace(spawn=spawn)


FACTORY_HOLE_8MM_CFG = _factory_asset(nist_assets.HOLE_8MM_CFG, "factory_hole_8mm.usd")
FACTORY_PEG_8MM_CFG = _factory_asset(nist_assets.ROD_8MM_CFG, "factory_peg_8mm.usd")
FACTORY_GEAR_BASE_CFG = _factory_asset(nist_assets.GEAR_BASE_CFG, "factory_gear_base.usd")
FACTORY_GEAR_SMALL_CFG = _factory_asset(nist_assets.SMALL_GEAR_CFG, "factory_gear_small.usd")
FACTORY_GEAR_MEDIUM_CFG = _factory_asset(nist_assets.MEDIUM_GEAR_CFG, "factory_gear_medium.usd")
FACTORY_GEAR_LARGE_CFG = _factory_asset(nist_assets.LARGE_GEAR_CFG, "factory_gear_large.usd")
# the medium gear with a stick to grasp it by, printable from the STL next to the USD
# the mass is the one of the gear scaled by the added volume
FACTORY_GEAR_MEDIUM_STICK_CFG = FACTORY_GEAR_MEDIUM_CFG.replace(
    spawn=FACTORY_GEAR_MEDIUM_CFG.spawn.replace(
        usd_path=f"{TACEX_ASSETS_DATA_DIR}/Props/factory_gear_medium_stick/factory_gear_medium_stick.usd",
        mass_props=sim_utils.MassCfg(mass=0.016),
    )
)
FACTORY_BOLT_M16_CFG = _factory_asset(nist_assets.BOLT_M16_CFG, "factory_bolt_m16.usd")
FACTORY_NUT_M16_CFG = _factory_asset(nist_assets.NUT_M16_CFG, "factory_nut_m16.usd")


@configclass
class PlateCfg(RigidObjectCfg):
    """The plate on the table. Its origin is the centre of its top face."""

    prim_path = "{ENV_REGEX_NS}/Plate"
    spawn = sim_utils.UsdFileCfg(
        usd_path=f"{TACEX_ASSETS_DATA_DIR}/Props/factory_plate_150mm.usd",
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
        physics_material=nist_assets.ASSEMBLY_CONTACT_MATERIAL_CFG,
    )
    init_state = RigidObjectCfg.InitialStateCfg(pos=(0.55, 0.0, TABLE_HEIGHT + PLATE_THICKNESS))
