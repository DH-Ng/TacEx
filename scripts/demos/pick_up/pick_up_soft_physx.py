"""Franka with two GelSight Mini gelpads simulated as PhysX deformables (FEM) picks up a rigid cube.

How it works:
    - Each soft gelpad is a PhysX volume deformable (``DeformableObject``), placed in front of the rigid gelpad link of
      the robot. The back ~1 mm of the soft pad overlaps the rigid gelpad, and a ``PhysxAutoDeformableAttachmentAPI``
      attachment (``deformableUtils.create_auto_deformable_attachment``) glues the overlapping nodes to the link.
      The rigid gelpad stays as hard backing (max. indentation = soft pad thickness - overlap).
    - Friction between pad and cube: static/dynamic friction of the deformable material + friction of the cube
      material (combined by PhysX).

Usage (single env only, the attachments are authored for env_0):
    uv run scripts/demos/pick_up/pick_up_soft_physx.py --viz kit          # watch it; sim mesh shown via --debug_vis
    uv run scripts/demos/pick_up/pick_up_soft_physx.py --viz none --max_steps 700
"""

from __future__ import annotations

import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Pick up a cube with a Franka that has soft (PhysX FEM) gelpads.")
parser.add_argument("--cube_size", type=float, default=0.03, help="Edge length of the cube [m].")
parser.add_argument("--cube_mass", type=float, default=0.05, help="Mass of the cube [kg].")
parser.add_argument("--cube_friction", type=float, default=1.0, help="Friction coefficient of the cube.")
parser.add_argument("--pad_friction", type=float, default=1.0, help="Friction coefficient of the soft gelpads.")
parser.add_argument("--pad_youngs_modulus", type=float, default=1.5e5, help="Young's modulus of the gel [Pa].")
parser.add_argument(
    "--debug_vis",
    default=True,
    action=argparse.BooleanOptionalAction,
    help="Show the simulation mesh of the soft pads.",
)
parser.add_argument(
    "--attach_collision_filtering",
    default=True,
    action=argparse.BooleanOptionalAction,
    help="Auto collision filtering between the pad and the plate it is attached to.",
)
parser.add_argument("--ccd", default=False, action=argparse.BooleanOptionalAction, help="Enable CCD.")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after N steps (0 = run until closed).")
add_launcher_args(parser)
args_cli = parser.parse_args()

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

import numpy as np
import torch
import traceback

import carb
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxCollisionCfg, PhysxDeformableBodyPropertiesCfg
from isaaclab_physx.sim.spawners.materials import PhysxDeformableBodyMaterialCfg
from pxr import Gf, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg, DeformableObjectCfg, RigidObjectCfg
from isaaclab.cloner import CloneCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from tacex import TacExRobotCfg

from tacex_assets import FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG

# link gsmini_gelpad_*: the rigid gelpad is 25 x 21 x 4 mm, link-frame z=0 is its back, +z points outwards.
# The soft pad replaces it: its front is the original gel surface (z = 4 mm). The plate collider of the sensor case
# (front at PLATE_FRONT_Z, measured and printed at start) is the hard stop and the attachment target: the soft pad
# overlaps it by ATTACH_OVERLAP, those nodes get attached to the plate.
RIGID_PAD_THICKNESS = 0.004
PLATE_FRONT_Z = 0.0010
ATTACH_OVERLAP = 0.001
PAD_THICKNESS = RIGID_PAD_THICKNESS - PLATE_FRONT_Z + ATTACH_OVERLAP
PAD_SIZE = (0.025, 0.021, PAD_THICKNESS)
PAD_CENTER_LOCAL = (-0.0002, 0.0005, RIGID_PAD_THICKNESS - PAD_THICKNESS / 2)


def forward_kinematics(stage, robot_path: str, joint_pos: dict[str, float]) -> dict[str, Gf.Matrix4d]:
    """World transforms of all bodies of the robot USD for the given joint positions (rad / m).

    PhysX parses the deformable attachments from the USD poses. The arm is reset to its initial joint positions after
    that, so the pads have to be authored at the poses of this configuration. Moving deformable nodes by hand later
    would leave their collision mesh behind.
    """
    robot = stage.GetPrimAtPath(robot_path)
    poses: dict[str, Gf.Matrix4d] = {}
    joints = []
    for prim in Usd.PrimRange(robot):
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            joints.append((prim, j, str(b0[0]) if b0 else None, str(b1[0]) if b1 else None))
    # bodies without a parent joint keep their USD pose
    for prim in Usd.PrimRange(robot):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            poses[str(prim.GetPath())] = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pending = [x for x in joints if x[3] is not None]
    for _ in range(len(pending) + 1):  # parents first
        for prim, j, b0, b1 in list(pending):
            if b0 is None or b0 not in poses or b1 is None:
                continue
            pending.remove((prim, j, b0, b1))
            t0 = Gf.Matrix4d().SetTransform(
                Gf.Rotation(Gf.Quatd(j.GetLocalRot0Attr().Get())), Gf.Vec3d(j.GetLocalPos0Attr().Get())
            )
            t1 = Gf.Matrix4d().SetTransform(
                Gf.Rotation(Gf.Quatd(j.GetLocalRot1Attr().Get())), Gf.Vec3d(j.GetLocalPos1Attr().Get())
            )
            q = joint_pos.get(prim.GetName(), 0.0)
            jm = Gf.Matrix4d(1.0)
            if prim.IsA(UsdPhysics.RevoluteJoint):
                axis = {"X": Gf.Vec3d.XAxis(), "Y": Gf.Vec3d.YAxis(), "Z": Gf.Vec3d.ZAxis()}[
                    UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()
                ]
                jm = Gf.Matrix4d().SetRotate(Gf.Rotation(axis, float(np.degrees(q))))
            elif prim.IsA(UsdPhysics.PrismaticJoint):
                axis = {"X": Gf.Vec3d.XAxis(), "Y": Gf.Vec3d.YAxis(), "Z": Gf.Vec3d.ZAxis()}[
                    UsdPhysics.PrismaticJoint(prim).GetAxisAttr().Get()
                ]
                jm = Gf.Matrix4d().SetTranslate(axis * q)
            poses[b1] = t1.GetInverse() * jm * t0 * poses[b0]
    return poses


def soft_pad_cfg(name: str) -> DeformableObjectCfg:
    return DeformableObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        cloning_contexts=("isaaclab.cloner:UsdReplicateContext",),  # PhysX deformables are parsed from USD
        spawn=sim_utils.MeshCuboidCfg(
            size=PAD_SIZE,
            edge_refinement=8.0,
            deformable_props=PhysxDeformableBodyPropertiesCfg(),
            collision_props=[PhysxCollisionCfg(rest_offset=0.0, contact_offset=0.001)],
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.1, 0.1)),
            physics_material=PhysxDeformableBodyMaterialCfg(
                youngs_modulus=args_cli.pad_youngs_modulus,
                poissons_ratio=0.45,
                density=1000.0,
                static_friction=args_cli.pad_friction,
                dynamic_friction=args_cli.pad_friction,
            ),
        ),
        init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5)),
        debug_vis=args_cli.debug_vis,
    )


@configclass
class SoftPickUpSceneCfg(InteractiveSceneCfg):
    filter_collisions = False
    clone_cfg = CloneCfg(clone_template="/World/env_{}")

    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2000)
    )


@configclass
class SoftPickUpEnvCfg(DirectRLEnvCfg):
    viewer: ViewerCfg = ViewerCfg(eye=(0.9, 0.5, 0.3), lookat=(0.5, 0.0, 0.1))
    decimation = 1
    sim: SimulationCfg = SimulationCfg(dt=1 / 120.0, render_interval=1, physics=PhysxCfg(enable_ccd=args_cli.ccd))
    scene: SoftPickUpSceneCfg = SoftPickUpSceneCfg(num_envs=1, env_spacing=1.5, replicate_physics=True)

    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/cube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.5, 0.0, args_cli.cube_size / 2)),
        spawn=sim_utils.CuboidCfg(
            size=(args_cli.cube_size,) * 3,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=16, solver_velocity_iteration_count=1
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=args_cli.cube_mass),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=args_cli.cube_friction, dynamic_friction=args_cli.cube_friction
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.1)),
        ),
    )
    robot: TacExRobotCfg = TacExRobotCfg.from_articulation_cfg(
        FRANKA_PANDA_ARM_GSMINI_GRIPPER_HIGH_PD_RIGID_CFG,
        ik_body_name="TCP",
        prim_path="{ENV_REGEX_NS}/Robot",
    )
    episode_length_s = 0
    action_space = 0
    observation_space = 0
    state_space = 0


class SoftPickUpEnv(DirectRLEnv):
    cfg: SoftPickUpEnvCfg

    def __init__(self, cfg: SoftPickUpEnvCfg, **kwargs):
        assert cfg.scene.num_envs == 1, "attachments are only authored for env_0"
        cfg.scene.robot = cfg.robot
        cfg.scene.cube = cfg.cube
        cfg.scene.pad_left = soft_pad_cfg("pad_left")
        cfg.scene.pad_right = soft_pad_cfg("pad_right")
        self._pad_local_np: dict[str, np.ndarray] = {}
        super().__init__(cfg, **kwargs)

        self.robot = self.scene["robot"]
        self.cube = self.scene["cube"]
        self.pads = {"left": self.scene["pad_left"], "right": self.scene["pad_right"]}
        self.pad_body_ids = {s: self.robot.find_bodies(f"gsmini_gelpad_{s}")[0][0] for s in self.pads}
        self.finger_ids = self.robot.find_joints("panda_finger.*")[0]
        self.ee_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.device)
        self.phase_name = "approach"
        self.step_count = 0
        self.pad_local = {
            s: torch.as_tensor(v, device=self.device, dtype=torch.float32)[None] for s, v in self._pad_local_np.items()
        }

    def _setup_scene(self):
        """Places the soft pads at the rigid gelpads and attaches them (USD authoring, before physics starts)."""
        from omni.physx.scripts import deformableUtils

        stage = self.sim.stage
        init_joints = {}
        for k, v in self.cfg.robot.init_state.joint_pos.items():
            init_joints[k] = v
        # expand "panda_finger_joint.*" style patterns
        import re

        joint_pos = {}
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/env_0/Robot")):
            if prim.IsA(UsdPhysics.Joint):
                for pat, v in init_joints.items():
                    if re.fullmatch(pat, prim.GetName()):
                        joint_pos[prim.GetName()] = v
        fk = forward_kinematics(stage, "/World/env_0/Robot", joint_pos)
        usd_poses = {
            path: UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            for path in fk
        }
        # PhysX computes the attachments from the USD poses, so author the arm in its initial joint configuration
        # (the pad then overlaps the plate at parse time and no teleporting is needed after the reset)
        for path, world_tf in fk.items():
            prim = stage.GetPrimAtPath(path)
            parent_tf = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            op_xform = UsdGeom.Xformable(prim)
            op_xform.ClearXformOpOrder()
            op_xform.AddTransformOp().Set(world_tf * parent_tf.GetInverse())
        for side in ("left", "right"):
            link = stage.GetPrimAtPath(f"/World/env_0/Robot/gsmini_gelpad_{side}")
            pad = stage.GetPrimAtPath(f"/World/env_0/pad_{side}")
            if not (link and pad):
                found = [
                    str(x.GetPath())
                    for x in stage.Traverse()
                    if "env_0" in str(x.GetPath()) and str(x.GetPath()).count("/") <= 4
                ]
                raise RuntimeError(
                    f"missing prims for {side} pad (link={bool(link)}, pad={bool(pad)}); env_0 prims: {found}"
                )
            usd_tf = usd_poses[str(link.GetPath())]
            link_tf = fk[str(link.GetPath())]  # gelpad pose at the initial joint positions
            offset = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*PAD_CENTER_LOCAL))
            # the soft pad replaces the rigid gelpad collider
            UsdPhysics.CollisionAPI(stage.GetPrimAtPath(f"{link.GetPath()}/mesh")).GetCollisionEnabledAttr().Set(False)
            plate = stage.GetPrimAtPath(f"/World/env_0/Robot/gelsight_mini_case_{side}/plate")
            plate_pts = np.array(UsdGeom.Mesh(plate.GetChild("mesh")).GetPointsAttr().Get())
            plate_tf = UsdGeom.Xformable(plate.GetChild("mesh")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            front = max(
                (link_tf.GetInverse().Transform(plate_tf.Transform(Gf.Vec3d(*map(float, pt))))[2] for pt in plate_pts)
            )
            print(
                f"[INFO] {side}: USD gelpad link pos {[round(v, 4) for v in usd_tf.ExtractTranslation()]}, FK for init joints {[round(v, 4) for v in link_tf.ExtractTranslation()]}, FK quat {link_tf.ExtractRotationQuat()}"
            )
            print(
                f"[INFO] {side}: plate front in gelpad frame z={front * 1000:.2f} mm (PLATE_FRONT_Z={PLATE_FRONT_Z * 1000:.2f})"
            )
            # the case collider overlaps the back of the gel (and the soft pad); only the plate is kept as hard stop
            case_mesh = stage.GetPrimAtPath(f"/World/env_0/Robot/gelsight_mini_case_{side}/case/mesh")
            UsdPhysics.CollisionAPI(case_mesh).GetCollisionEnabledAttr().Set(False)
            xform = UsdGeom.Xformable(pad)
            xform.ClearXformOpOrder()
            xform.AddTransformOp().Set(offset * link_tf)

            # node positions in the link frame (the cuboid is centered at the prim origin), same order as PhysX
            for prim in Usd.PrimRange(pad):
                if prim.HasAttribute("tetVertexIndices"):
                    pts = np.array(prim.GetAttribute("points").Get(), dtype=np.float64)
                    self._pad_local_np[side] = pts + np.array(PAD_CENTER_LOCAL)
                    break
            ok = deformableUtils.create_auto_deformable_attachment(
                stage, pad.GetPath().AppendChild("attachment"), pad.GetPath(), plate.GetPath()
            )
            att = stage.GetPrimAtPath(pad.GetPath().AppendChild("attachment"))
            att.GetAttribute("physxAutoDeformableAttachment:enableCollisionFiltering").Set(
                args_cli.attach_collision_filtering
            )
            print(f"[INFO] {side} pad attachment created: {ok}, {len(self._pad_local_np[side])} nodes")

    # MARK: scripted pick up

    def _targets(self):
        """Returns (ee pos in robot frame, finger target) for the current step."""
        cube_pos = self.cube.data.default_root_pose.torch[:, :3] + self.scene.env_origins
        base = self.robot.data.root_link_pos_w.torch
        z_grasp = self.cfg.cube.init_state.pos[2] + 0.005
        t = self.step_count
        t_descend, t_close, t_lift = 150, 450, 600
        if t < t_descend:
            self.phase_name, z, finger = "approach", z_grasp + 0.12, 0.04
        elif t < t_descend + 60:
            self.phase_name, z, finger = "descend", z_grasp, 0.04
        elif t < t_lift:
            self.phase_name, z, finger = (
                "close",
                z_grasp,
                0.04 * max(0.0, 1.0 - (t - t_descend - 60) / (t_close - t_descend - 60)),
            )
        else:
            self.phase_name = "lift"
            z, finger = z_grasp + min(0.15, 0.15 * (t - t_lift) / 150), 0.0
        goal = cube_pos.clone()
        goal[:, 2] = z
        return goal - base, finger

    def _pre_physics_step(self, actions):
        ee_pos, finger = self._targets()
        self.robot.set_ee_pose_target(ee_pos, self.ee_quat)
        self.robot.set_joint_position_target_index(
            target=torch.full((self.num_envs, 2), finger, device=self.device), joint_ids=self.finger_ids
        )

    def _apply_action(self):
        self.step_count += 1

    def _get_dones(self):
        z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return z, z

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_observations(self):
        return {}

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        pose = self.cube.data.default_root_pose.torch[env_ids].clone()
        pose[:, :3] += self.scene.env_origins[env_ids]
        self.cube.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.cube.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(len(env_ids), 6, device=self.device), env_ids=env_ids
        )
        joint_pos = self.robot.data.default_joint_pos.torch[env_ids].clone()
        self.robot.set_joint_position_target_index(target=joint_pos, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=env_ids)
        self.step_count = 0


def main():
    cfg = SoftPickUpEnvCfg()
    cfg.sim.device = args_cli.device if args_cli.device is not None else cfg.sim.device
    env = SoftPickUpEnv(cfg)
    env.reset()
    for sd, bid in env.pad_body_ids.items():
        print(
            f"[INFO] {sd}: sim gelpad link pos after reset {[round(v, 4) for v in env.robot.data.body_link_pose_w.torch[0, bid, :3].tolist()]} quat(xyzw) {[round(v, 3) for v in env.robot.data.body_link_pose_w.torch[0, bid, 3:].tolist()]}"
        )
    for sd, bid in env.pad_body_ids.items():
        lp = env.robot.data.body_link_pose_w.torch[0, bid]
        nodes = env.pads[sd].data.nodal_pos_w.torch[0, :, :3] - lp[:3]
        local = math_utils.quat_apply_inverse(lp[3:].expand(nodes.shape[0], -1), nodes)
        print(
            f"[INFO] {sd} pad nodes in gelpad frame [mm]: min {[round(v * 1000, 1) for v in local.min(0).values.tolist()]} max {[round(v * 1000, 1) for v in local.max(0).values.tolist()]}"
        )
    print("[INFO]: Setup complete...")

    z0 = env.cube.data.root_link_pos_w.torch[0, 2].item()
    while simulation_app.is_running():
        env._pre_physics_step(None)
        env._apply_action()
        env.scene.write_data_to_sim()
        env.sim.step(render=True)
        env.scene.update(dt=env.physics_dt)

        if env.step_count % 30 == 0:
            cube_pos = env.cube.data.root_link_pos_w.torch[0]
            gap = {s: (p.data.nodal_pos_w.torch[0, :, :3].mean(0)[1] - cube_pos[1]).item() for s, p in env.pads.items()}
            print(
                f"step {env.step_count:4d} [{env.phase_name:8s}] cube z={cube_pos[2].item():.4f} (lifted "
                f"{cube_pos[2].item() - z0:+.4f} m) pad-center y offset to cube: L={gap['left']:+.4f} R={gap['right']:+.4f}"
            )
        if env.step_count in (1, 5, 15, 30, 60, 100):
            for sd, bid in env.pad_body_ids.items():
                lp = env.robot.data.body_link_pose_w.torch[0, bid]
                nodes = env.pads[sd].data.nodal_pos_w.torch[0, :, :3] - lp[:3]
                local = math_utils.quat_apply_inverse(lp[3:].expand(nodes.shape[0], -1), nodes)
                print(
                    f"  t={env.step_count} {sd} pad in link frame [mm]: min {[round(v * 1000, 1) for v in local.min(0).values.tolist()]} max {[round(v * 1000, 1) for v in local.max(0).values.tolist()]}"
                )
        if env.step_count % 150 == 0:
            # soft pad thickness along the grasp axis (y) and distance of its front face to the cube face
            cube_y = env.cube.data.root_link_pos_w.torch[0, 1].item()
            for sd, sign in (("left", -1.0), ("right", 1.0)):
                y = env.pads[sd].data.nodal_pos_w.torch[0, :, 1]
                front = (y.max() if sign < 0 else y.min()).item()
                back = (y.min() if sign < 0 else y.max()).item()
                gap = (cube_y + sign * args_cli.cube_size / 2 - front) * -sign
                print(
                    f"  {sd} pad: thickness {abs(front - back) * 1000:.2f} mm (rest {PAD_THICKNESS * 1000:.2f}), front face to cube face {gap * 1000:+.2f} mm"
                )
        if args_cli.max_steps and env.step_count >= args_cli.max_steps:
            break
    env.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        carb.log_error(err)
        carb.log_error(traceback.format_exc())
        raise
    finally:
        simulation.close()
