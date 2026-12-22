"""Creates a GelSight-like sensor asset (USD) and its sensor config from STL meshes of the case and the gelpad.

The USD has the same layout as ``Sensors/GelSight_Mini/GelSight_Mini.usd``:

* ``Case``: rigid body with the case mesh (convex hull collider) and an invisible ``plate`` collider behind the gel
  surface, which stops grasped objects at ``--max_indentation_depth``.
* ``Gelpad``: the welded gelpad mesh with a cutout material (hidden from all cameras and the viewport).
  Its variant set ``physics`` is ``none`` (default, e.g. for UIPC) or
  ``physx_rigid`` (rigid body with a compliant contact material).

The sensor frame (origin of the USD) is the camera: it looks along +z, with +x and +y as image right and down.

The camera is given in the frame of the STL files. Both meshes must be in that same frame. Does not need Isaac Sim.

Example (STL files in mm, camera looking along +z of the CAD frame):

    python scripts/tools/assets/create_gelsight_sensor.py --case case.stl --gelpad gelpad.stl --stl_unit mm \\
        --camera_pos 0 0 0 --max_indentation_depth 2.5 --output my_sensor/MySensor.usd

Calibration data for the optical/marker simulation is not created: it has to be recorded with the real sensor.
"""

import argparse
import numpy as np
import re
import trimesh
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

REST_OFFSET = 0.5e-3
"""Rest offset of the case and plate colliders (m): objects stop this far in front of them."""
PLATE_THICKNESS = 10e-3


def load_mesh(path: str, scale: float, rotation: np.ndarray, camera_pos: np.ndarray) -> trimesh.Trimesh:
    """Loads an STL (vertices are welded) and transforms it into the sensor frame, in meters."""
    mesh = trimesh.load(path, force="mesh")
    mesh.vertices = (mesh.vertices - camera_pos) @ rotation.T * scale
    mesh.merge_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    return mesh


def camera_rotation(view_dir, image_right) -> np.ndarray:
    """Rotation from the CAD frame to the sensor frame (rows: sensor axes in CAD coordinates)."""
    z = np.array(view_dir, dtype=float)
    z /= np.linalg.norm(z)
    x = np.array(image_right, dtype=float)
    x -= z * (x @ z)
    if np.linalg.norm(x) < 1e-6:
        raise ValueError("--camera_right must not be parallel to --camera_dir.")
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


def define_xform(stage: Usd.Stage, path: str, z: float = 0.0) -> Usd.Prim:
    xform = UsdGeom.Xform.Define(stage, path)
    xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, z))
    return xform.GetPrim()


def define_mesh(stage: Usd.Stage, path: str, mesh: trimesh.Trimesh, material: UsdShade.Material) -> Usd.Prim:
    usd_mesh = UsdGeom.Mesh.Define(stage, path)
    points = Vt.Vec3fArray.FromNumpy(np.asarray(mesh.vertices, dtype=np.float32))
    usd_mesh.CreatePointsAttr(points)
    usd_mesh.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    usd_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh.faces.astype(np.int32).ravel()))
    normals = np.repeat(mesh.face_normals, 3, axis=0).astype(np.float32)  # flat shading
    usd_mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
    usd_mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    usd_mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    UsdShade.MaterialBindingAPI.Apply(usd_mesh.GetPrim()).Bind(material)
    # keeps the sensor's own meshes out of the depth image of the sensor camera, which sits behind them
    for name in ("doNotCastShadows", "invisibleToSecondaryRays"):
        UsdGeom.PrimvarsAPI(usd_mesh).CreatePrimvar(name, Sdf.ValueTypeNames.Bool).Set(True)
    return usd_mesh.GetPrim()


def define_visual_material(stage: Usd.Stage, path: str, color: tuple) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def define_cutout_material(stage: Usd.Stage, path: str, color: tuple) -> UsdShade.Material:
    """OmniPBR with the whole surface cut out, so that the gel does not show up in the sensor camera.

    Isaac Lab 3.0 ignores the primvars of :func:`define_mesh` for the gel, and transparent materials still show up in
    the depth image. Disable ``enable_opacity`` to see the gel.
    """
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("opacity_threshold", Sdf.ValueTypeNames.Float).Set(0.5)
    for output in (material.CreateSurfaceOutput, material.CreateDisplacementOutput, material.CreateVolumeOutput):
        output("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return material


def set_physx_attrs(prim: Usd.Prim, api: str, attrs: dict):
    """Applies a PhysX schema by name: the PhysX schema classes are only available inside Isaac Sim."""
    prim.AddAppliedSchema(api)
    for name, value in attrs.items():
        type_name = {bool: Sdf.ValueTypeNames.Bool, float: Sdf.ValueTypeNames.Float, str: Sdf.ValueTypeNames.Token}
        prim.CreateAttribute(name, type_name[type(value)]).Set(value)


def add_collider(prim: Usd.Prim, contact_offset: float, rest_offset: float):
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    offsets = {"physxCollision:contactOffset": contact_offset, "physxCollision:restOffset": rest_offset}
    set_physx_attrs(prim, "PhysxCollisionAPI", offsets)


def add_rigid_body(prim: Usd.Prim):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    set_physx_attrs(prim, "PhysxRigidBodyAPI", {"physxRigidBody:enableCCD": True})


def create_sensor_usd(
    output: Path,
    case: trimesh.Trimesh,
    gelpad: trimesh.Trimesh,
    max_indentation_depth: float,
    case_mass: float = 0.02,
    stiffness: float = 10.0,
    damping: float = 5.0,
    friction: float = 1.5,
) -> dict:
    """Writes the sensor USD for meshes in the sensor frame (m) and returns the dimensions for the sensor config."""
    back, surface = gelpad.bounds[:, 2]
    height = surface - back
    if back <= 0.0:
        raise ValueError("The gelpad must be in front of the camera (+z). Check --camera_pos and --camera_dir.")
    if not 0.0 < max_indentation_depth < height:
        raise ValueError(f"max_indentation_depth must be between 0 and the gelpad thickness ({1000 * height:.2f} mm).")
    plate_front = surface - max_indentation_depth - REST_OFFSET
    case_front = case.bounds[1, 2]
    if case_front >= plate_front:
        raise ValueError(
            f"The case reaches {1000 * case_front:.2f} mm in front of the camera and would stop objects before the"
            " plate does. The largest possible max_indentation_depth is below"
            f" {1000 * (surface - case_front - REST_OFFSET):.2f} mm."
        )

    name = re.sub(r"\W", "_", output.stem)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(define_xform(stage, f"/{name}"))

    # case with the plate
    case_prim = define_xform(stage, f"/{name}/Case")
    add_rigid_body(case_prim)
    UsdPhysics.MassAPI.Apply(case_prim).CreateMassAttr(case_mass)
    case_look = define_visual_material(stage, f"/{name}/Case/Looks/Case", (0.6, 0.6, 0.6))
    define_xform(stage, f"/{name}/Case/case")
    add_collider(define_mesh(stage, f"/{name}/Case/case/mesh", case, case_look), 1.0e-3, REST_OFFSET)

    size = gelpad.extents[0], gelpad.extents[1], min(PLATE_THICKNESS, plate_front)
    plate = trimesh.creation.box(extents=size)
    plate.apply_translation((*gelpad.bounds[:, :2].mean(axis=0), plate_front - size[2] / 2))
    plate_xform = define_xform(stage, f"/{name}/Case/plate")
    UsdGeom.Imageable(plate_xform).MakeInvisible()
    add_collider(define_mesh(stage, f"/{name}/Case/plate/mesh", plate, case_look), 1.5e-3, REST_OFFSET)

    # gelpad: the mesh is relative to its back side
    gel_prim = define_xform(stage, f"/{name}/Gelpad", back)
    gel_look = define_cutout_material(stage, f"/{name}/Gelpad/Looks/Gel", (0.02, 0.02, 0.02))
    local = gelpad.copy()
    local.apply_translation((0.0, 0.0, -back))
    gel_mesh = define_mesh(stage, f"/{name}/Gelpad/mesh", local, gel_look)

    variants = gel_prim.GetVariantSets().AddVariantSet("physics")
    variants.AddVariant("none")
    variants.AddVariant("physx_rigid")
    variants.SetVariantSelection("physx_rigid")
    with variants.GetVariantEditContext():
        add_rigid_body(gel_prim)
        add_collider(gel_mesh, 5.0e-3, 0.0)
        material = UsdShade.Material.Define(stage, f"/{name}/Gelpad/gelpad_material")
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(friction)
        physics.CreateDynamicFrictionAttr(friction)
        physics.CreateRestitutionAttr(0.0)
        set_physx_attrs(
            material.GetPrim(),
            "PhysxMaterialAPI",
            {
                "physxMaterial:compliantContactStiffness": float(stiffness),
                "physxMaterial:compliantContactDamping": float(damping),
                "physxMaterial:dampingCombineMode": "max",
            },
        )
        UsdShade.MaterialBindingAPI(gel_mesh).Bind(material, materialPurpose="physics")
    variants.SetVariantSelection("none")
    stage.GetRootLayer().Save()

    return {
        "case": case.extents,
        "gelpad": (gelpad.extents[0], gelpad.extents[1], height),
        "underside_distance": back,
        "surface_distance": surface,
    }


def write_sensor_cfg(output: Path, dims: dict, max_indentation_depth: float, resolution, mm_per_pixel: float) -> Path:
    """Writes the matching sensor config next to the USD. Simulation approaches have to be added by the user."""
    name = re.sub(r"\W", "_", output.stem)
    width, height = resolution
    case_x, case_y, case_z = (float(round(v, 6)) for v in dims["case"])
    gel_x, gel_y, gel_z = (float(round(v, 6)) for v in dims["gelpad"])
    back, surface = float(round(dims["underside_distance"], 6)), float(round(dims["surface_distance"], 6))
    path = output.with_name(f"{name.lower()}_cfg.py")
    path.write_text(f'''"""Sensor config for {output.name}, created by scripts/tools/assets/create_gelsight_sensor.py.

Use it with ``prim_path`` set to the ``Case`` prim of the sensor. Add the simulation approaches (optical_sim_cfg etc.)
with the calibration data of your sensor.
"""

from tacex import GelSightSensorCfg

{name.upper()}_CFG = GelSightSensorCfg(
    case_dimensions=GelSightSensorCfg.Dimensions(width={case_y}, length={case_x}, height={case_z}),
    gelpad_dimensions=GelSightSensorCfg.Dimensions(width={gel_y}, length={gel_x}, height={gel_z}),
    gelpad_underside_to_camera_distance_m={back},
    max_indentation_depth={max_indentation_depth},
    sensor_camera_cfg=GelSightSensorCfg.SensorCameraCfg(
        resolution=({width}, {height}),
        clipping_range_m=({back}, {round(surface + 0.001, 6)}),
        camera_pos_offset=(0.0, 0.0, 0.0),
        mm_per_pixel={mm_per_pixel},
        reference_img_res=({width}, {height}),
    ),
    data_types=["camera_depth", "height_map"],
)
''')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="STL of the sensor case.")
    parser.add_argument("--gelpad", required=True, help="STL of the gelpad (closed surface).")
    parser.add_argument("--output", required=True, type=Path, help="USD file to create.")
    parser.add_argument("--stl_unit", choices=["m", "mm"], default="mm", help="Unit of the STL files and --camera_pos.")
    parser.add_argument("--camera_pos", nargs=3, type=float, required=True, help="Camera position in the STL frame.")
    parser.add_argument(
        "--camera_dir", nargs=3, type=float, default=(0, 0, 1), help="View direction (towards the gel)."
    )
    parser.add_argument("--camera_right", nargs=3, type=float, default=(1, 0, 0), help="Direction of image right.")
    parser.add_argument("--max_indentation_depth", type=float, required=True, help="In mm.")
    parser.add_argument("--resolution", nargs=2, type=int, default=(320, 240), help="Tactile image width and height.")
    parser.add_argument("--mm_per_pixel", type=float, default=0.0634, help="Scale of the real image at --resolution.")
    parser.add_argument("--case_mass", type=float, default=0.02, help="In kg.")
    parser.add_argument("--stiffness", type=float, default=10.0, help="Compliant contact stiffness of the gelpad.")
    parser.add_argument("--damping", type=float, default=5.0, help="Compliant contact damping of the gelpad.")
    parser.add_argument("--friction", type=float, default=1.5, help="Friction of the gelpad.")
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"{args.output} exists already.")
    scale = 1e-3 if args.stl_unit == "mm" else 1.0
    rotation = camera_rotation(args.camera_dir, args.camera_right)
    case, gelpad = (load_mesh(p, scale, rotation, np.array(args.camera_pos)) for p in (args.case, args.gelpad))
    if not gelpad.is_watertight:
        print("[WARNING] The gelpad mesh is not watertight, tet meshing (UIPC) may fail.")

    depth = args.max_indentation_depth / 1000
    dims = create_sensor_usd(
        args.output, case, gelpad, depth, args.case_mass, args.stiffness, args.damping, args.friction
    )
    cfg_path = write_sensor_cfg(args.output, dims, depth, args.resolution, args.mm_per_pixel)
    print(f"Created {args.output} and {cfg_path}")
    print(
        f"Gel surface {1000 * dims['surface_distance']:.2f} mm from the camera, gel thickness"
        f" {1000 * dims['gelpad'][2]:.2f} mm, maximum indentation {args.max_indentation_depth:.2f} mm."
    )


if __name__ == "__main__":
    main()
