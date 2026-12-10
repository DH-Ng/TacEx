"""A fixed base robot simulated purely in UIPC. Isaac Sim only renders it."""

from __future__ import annotations

import numpy as np
import torch
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING

import omni.usd
import usdrt
import usdrt.hierarchy
from uipc import Animation, Matrix4x4, builtin, view
from uipc.constitution import (
    AffineBodyConstitution,
    AffineBodyDrivingPrismaticJoint,
    AffineBodyDrivingRevoluteJoint,
    AffineBodyPrismaticJoint,
    AffineBodyRevoluteJoint,
    ElasticModuli,
    SoftVertexTriangleStitch,
)
from uipc.core import AffineBodyStateAccessorFeature
from uipc.geometry import (
    closest_vertex_triangle_pairs,
    extract_surface,
    label_surface,
    label_triangle_orient,
    linemesh,
    tetmesh,
)
from uipc.unit import MPa

import isaaclab.utils.math as math_utils
import isaaclab.utils.string as string_utils
from isaaclab.controllers import DifferentialIKController

from ..constraints.uipc_carrier_attachment import _hull_tets
from .usd_articulation import parse_articulation, remove_physics

if TYPE_CHECKING:
    from ...sim import UipcSim
    from ..deformable import UipcDeformableObject
    from .uipc_robot_cfg import UipcRobotCfg


class UipcRobotData:
    """State of a :class:`UipcRobot`. The first dimension is the number of instances (always 1)."""

    joint_names: list[str]
    body_names: list[str]
    default_joint_pos: torch.Tensor
    default_joint_vel: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor
    joint_pos_target: torch.Tensor
    body_pos_w: torch.Tensor
    body_quat_w: torch.Tensor

    @property
    def body_pose_w(self) -> torch.Tensor:
        return torch.cat((self.body_pos_w, self.body_quat_w), dim=-1)

    @property
    def root_pose_w(self) -> torch.Tensor:
        return self.body_pose_w[:, 0]

    @property
    def root_pos_w(self) -> torch.Tensor:
        return self.body_pos_w[:, 0]

    @property
    def root_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, 0]


class UipcRobotAttachment:
    """Soft body stitched to a link of a :class:`UipcRobot` (two-way coupled by the UIPC solver)."""

    def __init__(self, uipc_object: UipcDeformableObject, body_name: str, radius: float, youngs_modulus: float):
        self.uipc_object = uipc_object
        self.body_name = body_name
        self.radius = radius
        self.youngs_modulus = youngs_modulus
        self.group = -1
        self.attachment_points_idx: np.ndarray | None = None
        self._robot: UipcRobot | None = None

    def aim_positions(self) -> np.ndarray:
        """Where the attached vertices would be (world), if they moved rigidly with the link. Shape is (K, 3)."""
        default = self.uipc_object.default_nodal_state_w[0, :, :3].cpu().numpy()[self.attachment_points_idx]
        transform = self._robot._group_transforms[self.group]
        return default @ transform[:3, :3].T + transform[:3, 3]


class UipcRobot:
    """Fixed base robot in UIPC with the interface of an Isaac Lab articulation (the commonly used part).

    The links are affine bodies (convex hulls of the collision meshes; links connected by fixed joints form one body),
    connected by UIPC joints with position drives. The links do not collide in UIPC; soft bodies like gelpads are
    attached with :meth:`attach`, as with an Isaac robot and a carrier attachment. Differences to a PhysX articulation:

    - only joint position targets (and IK), no velocity or effort control: the drives are stiff constraints with a
      speed limit and without force limit. Prismatic joints can be made compliant (:attr:`UipcRobotCfg.joint_stiffness`),
    - inertia from the convex hulls, with the masses of the USD,
    - gravity acts on the links, the drives hold against it (no gravity compensation),
    - joint limits only clamp the targets,
    - single instance.

    Create the robot after the :class:`UipcSim`, attach the soft bodies, then call :meth:`UipcSim.setup_sim` and
    ``sim.reset()``. As with an articulation, call :meth:`write_data_to_sim` before and :meth:`update` after each step.
    """

    def __init__(self, cfg: UipcRobotCfg, uipc_sim: UipcSim):
        self.cfg = cfg
        self.uipc_sim = uipc_sim
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        stage = omni.usd.get_context().get_stage()
        prim = stage.DefinePrim(cfg.prim_path, "Xform")
        prim.GetReferences().AddReference(cfg.usd_path)
        translate = prim.GetAttribute("xformOp:translate")
        if translate:
            translate.Set(type(translate.Get())(*cfg.init_pos))
        else:
            from pxr import UsdGeom

            UsdGeom.XformCommonAPI(prim).SetTranslate(cfg.init_pos)
        self._articulation = parse_articulation(prim)
        remove_physics(prim)

        links, joints = self._articulation.links, self._articulation.joints
        self.data = UipcRobotData()
        self.data.joint_names = [j.name for j in joints]
        self.data.body_names = [link.name for link in links]
        self._lower = np.array([j.lower for j in joints])
        self._upper = np.array([j.upper for j in joints])
        default = np.zeros(len(joints))
        if cfg.init_joint_pos:
            ids, _, values = string_utils.resolve_matching_names_values(cfg.init_joint_pos, self.data.joint_names)
            default[ids] = values
        ids, _, values = string_utils.resolve_matching_names_values(cfg.max_joint_velocity, self.data.joint_names)
        self._max_velocity = np.zeros(len(joints))
        self._max_velocity[ids] = values

        # stiffness of the compliant drives, 0 for the stiff ones
        self._stiffness = np.zeros(len(joints))
        if cfg.joint_stiffness:
            ids, names, values = string_utils.resolve_matching_names_values(cfg.joint_stiffness, self.data.joint_names)
            if not all(joints[i].prismatic for i in ids):
                raise ValueError(f"`joint_stiffness` supports prismatic joints only, got {names}.")
            self._stiffness[ids] = values

        self.data.default_joint_pos = self._tensor(default)
        self.data.default_joint_vel = torch.zeros_like(self.data.default_joint_pos)
        self.data.joint_pos = torch.zeros_like(self.data.default_joint_pos)
        self.data.joint_vel = torch.zeros_like(self.data.default_joint_pos)
        self.data.joint_pos_target = torch.zeros_like(self.data.default_joint_pos)
        self._q = np.zeros(len(joints))  # current joint positions
        self._q_previous = self._q.copy()
        self._target = np.zeros(len(joints))
        self._aim = np.zeros(len(joints))  # drive aim of the last step
        self._group_transforms = np.tile(np.eye(4), (self._articulation.num_groups, 1, 1))  # motion since spawn
        self._update_body_data()

        self._attachments: list[UipcRobotAttachment] = []
        self._body_slots = []
        self._state_geos = None
        self._joint_slots = []

        # IK
        self._ik_body_idx = self.find_bodies(cfg.ik_body_name)[0][0]
        self._ik_joint_ids = self.find_joints(cfg.ik_joint_names)[0]
        self._ik_controller = DifferentialIKController(cfg=cfg.ik_controller_cfg, num_envs=1, device=self.device)
        self._ik_command = torch.zeros((1, 7), device=self.device)
        self._cartesian = False

        self._setup_visuals()
        uipc_sim.add_pre_setup_callback(self._build)
        uipc_sim.add_post_step_callback(self._post_step)

    """
    Articulation interface.
    """

    @property
    def num_instances(self) -> int:
        return 1

    @property
    def is_fixed_base(self) -> bool:
        return True

    @property
    def num_joints(self) -> int:
        return len(self.data.joint_names)

    @property
    def joint_names(self) -> list[str]:
        return self.data.joint_names

    @property
    def body_names(self) -> list[str]:
        return self.data.body_names

    @property
    def ik_joint_ids(self) -> list[int]:
        return self._ik_joint_ids

    def find_joints(self, name_keys: str | Sequence[str], preserve_order: bool = False):
        return string_utils.resolve_matching_names(name_keys, self.data.joint_names, preserve_order)

    def find_bodies(self, name_keys: str | Sequence[str], preserve_order: bool = False):
        return string_utils.resolve_matching_names(name_keys, self.data.body_names, preserve_order)

    def set_joint_position_target(self, target: torch.Tensor, joint_ids=None, env_ids=None):
        """Sets joint position targets, shape (1, num_joints) or (1, len(joint_ids))."""
        ids = slice(None) if joint_ids is None else joint_ids
        values = np.asarray(torch.as_tensor(target).detach().cpu(), dtype=np.float64).reshape(-1)
        self._target[ids] = values
        self._target = np.clip(self._target, self._lower, self._upper)
        self.data.joint_pos_target = self._tensor(self._target)
        selected = np.arange(self.num_joints)[ids]
        if set(selected.tolist()) & set(self._ik_joint_ids):
            self._cartesian = False

    def set_ee_pose_target(self, pos: torch.Tensor, quat: torch.Tensor, env_ids=None):
        """Sets a Cartesian target (root frame) for the IK body, applied in :meth:`write_data_to_sim`."""
        self._ik_command[:, :3] = pos
        self._ik_command[:, 3:] = quat
        self._ik_controller.set_command(self._ik_command)
        self._cartesian = True

    def compute_ik_joint_targets(self) -> torch.Tensor:
        """Joint position targets of the IK joints for the current Cartesian command, shape (1, len(ik_joints))."""
        root = self.data.root_pose_w
        body = self.data.body_pose_w[:, self._ik_body_idx]
        pos_b, quat_b = math_utils.subtract_frame_transforms(root[:, :3], root[:, 3:], body[:, :3], body[:, 3:])
        jacobian = self._tensor(self._jacobian(self._ik_body_idx)[:, self._ik_joint_ids])
        to_base = math_utils.matrix_from_quat(math_utils.quat_inv(root[:, 3:]))
        jacobian = torch.cat((to_base @ jacobian[:, :3], to_base @ jacobian[:, 3:]), dim=1)
        joint_pos = self.data.joint_pos[:, self._ik_joint_ids]
        return self._ik_controller.compute(pos_b, quat_b, jacobian, joint_pos)

    def write_data_to_sim(self):
        if self._cartesian:
            self._target[self._ik_joint_ids] = self.compute_ik_joint_targets()[0].cpu().numpy()
            self._target = np.clip(self._target, self._lower, self._upper)
            self.data.joint_pos_target = self._tensor(self._target)
        # the drives read the targets in the animator, during the next uipc step

    def update(self, dt: float):
        self.data.joint_vel = self._tensor((self._q - self._q_previous) / self.uipc_sim.cfg.dt)

    def reset(self, env_ids=None):
        self._ik_controller.reset()
        self._cartesian = False

    def write_joint_state_to_sim(self, position: torch.Tensor, velocity: torch.Tensor | None = None, **kwargs):
        """Teleports the robot and its attached soft bodies to the joint positions, with zero velocity.

        ``velocity`` is ignored. Call it after the UIPC sim is set up. There is no collision detection.
        """
        self._require_built()
        q = np.asarray(torch.as_tensor(position).detach().cpu(), dtype=np.float64).reshape(self.num_joints)
        self._q = q.copy()
        self._q_previous = q.copy()
        self._aim = q.copy()
        self._group_transforms = self._forward_kinematics(q)

        if self._state_geos is None:
            self._state_accessor = self.uipc_sim.world.features().find(AffineBodyStateAccessorFeature)
            self._state_geos = []
            for slot in self._body_slots:
                offset = slot.geometry().meta().find(builtin.backend_abd_body_offset).view()
                geo = self._state_accessor.create_geometry(body_offset=offset, body_count=1)
                geo.instances().create(builtin.transform, Matrix4x4.Zero())
                geo.instances().create(builtin.velocity, Matrix4x4.Zero())
                self._state_geos.append(geo)
        for transform, geo in zip(self._group_transforms, self._state_geos):
            view(geo.transforms())[0] = transform
            view(geo.instances().find(builtin.velocity))[:] = 0.0
            self._state_accessor.copy_from(geo)
        for attachment in self._attachments:
            obj = attachment.uipc_object
            default = obj.default_nodal_state_w[0, :, :3]
            transform = torch.as_tensor(
                self._group_transforms[attachment.group], dtype=default.dtype, device=default.device
            )
            positions = (default @ transform[:3, :3].T + transform[:3, 3])[None]
            obj.write_nodal_pos_to_sim(positions)
            obj.write_nodal_velocity_to_sim(torch.zeros_like(positions))
        self.uipc_sim.world.retrieve()
        self.data.joint_pos = self._tensor(q)
        self.data.joint_vel = torch.zeros_like(self.data.joint_pos)
        self._update_body_data()
        self._update_visuals()

    def compute_drive_forces(self) -> np.ndarray:
        """Force of the compliant drives of the last step [N], 0 for the stiff drives. Shape is (num_joints,).

        Quasi-statically, it equals the load on the joint."""
        return self._stiffness * (self._aim - self._q)

    """
    UIPC.
    """

    def attach(
        self, uipc_object: UipcDeformableObject, body_name: str, radius: float = 5e-4, youngs_modulus: float = 1e7
    ) -> UipcRobotAttachment:
        """Attaches a soft body to a link: its vertices within ``radius`` of the link's collision meshes are stitched
        to the link. Call it before :meth:`UipcSim.setup_sim`."""
        if self._body_slots:
            raise RuntimeError("Attach the soft bodies before the UIPC sim is set up.")
        attachment = UipcRobotAttachment(uipc_object, body_name, radius, youngs_modulus)
        attachment._robot = self
        attachment.group = self._articulation.links[self.find_bodies(body_name)[0][0]].group
        self._attachments.append(attachment)
        return attachment

    """
    Internal helpers.
    """

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.tensor(np.asarray(array), dtype=torch.float32, device=self.device)[None]

    def _require_built(self):
        if not self._body_slots:
            raise RuntimeError("The robot is not part of the UIPC sim yet, call `UipcSim.setup_sim()` first.")

    def _build(self):
        """Adds bodies, joints and stitches to the UIPC scene (after all other objects)."""
        scene = self.uipc_sim.scene
        tabular = scene.contact_tabular()
        element = tabular.create(f"uipc_robot_{self.cfg.prim_path}")
        tabular.insert(element, tabular.default_element(), 0.0, 0.0, False)
        tabular.insert(element, element, 0.0, 0.0, False)

        meshes = []
        for group in range(self._articulation.num_groups):
            links = [link for link in self._articulation.links if link.group == group]
            points, tets, offset, volume = [], [], 0, 0.0
            for link in links:
                for mesh_points in link.collision_points:
                    p, t = _hull_tets(mesh_points)
                    v = p[t]
                    volume += np.abs(np.linalg.det(v[:, 1:] - v[:, :1])).sum() / 6.0
                    points.append(p)
                    tets.append(t + offset)
                    offset += p.shape[0]
            if not points:
                raise ValueError(f"Links {[link.name for link in links]} have no collision meshes.")
            mesh = tetmesh(np.vstack(points), np.vstack(tets).astype(np.int32))
            label_surface(mesh)
            label_triangle_orient(mesh)
            mass = sum(link.mass for link in links)
            AffineBodyConstitution().apply_to(mesh, self.cfg.link_stiffness * MPa, mass_density=mass / volume)
            if group == 0:
                view(mesh.instances().find(builtin.is_fixed))[0] = 1
            element.apply_to(mesh)
            obj = scene.objects().create(f"{self.cfg.prim_path}/body_{group}")
            slot, rest_slot = obj.geometries().create(mesh)
            self._body_slots.append(slot)
            meshes.append((mesh, slot, rest_slot))
            surface = extract_surface(mesh)
            offsets = self.uipc_sim._surf_vertex_offsets
            offsets.append(offsets[-1] + surface.positions().view().shape[0])

        for i, joint in enumerate(self._articulation.joints):
            edge = linemesh(
                np.stack((joint.anchor - 0.05 * joint.axis, joint.anchor + 0.05 * joint.axis)),
                np.array([[0, 1]], dtype=np.int32),
            )
            anchor_type = AffineBodyPrismaticJoint if joint.prismatic else AffineBodyRevoluteJoint
            drive_type = AffineBodyDrivingPrismaticJoint if joint.prismatic else AffineBodyDrivingRevoluteJoint
            anchor_type().apply_to(
                edge, [self._body_slots[joint.parent]], [self._body_slots[joint.child]], self.cfg.joint_strength_ratio
            )
            ratio = self.cfg.drive_strength_ratio
            if self._stiffness[i] > 0.0:
                # UIPC drive energy: ratio * (m_parent + m_child) * error^2, scaled by 1 / dt^2
                mass = sum(link.mass for link in self._articulation.links if link.group in (joint.parent, joint.child))
                ratio = self._stiffness[i] * self.uipc_sim.cfg.dt**2 / (2.0 * mass)
            drive_type().apply_to(edge, ratio)
            obj = scene.objects().create(f"{self.cfg.prim_path}/{joint.name}")
            slot, _ = obj.geometries().create(edge)
            self._joint_slots.append(slot)
            scene.animator().insert(obj, self._drive_animation(i))

        for attachment in self._attachments:
            self._stitch(attachment, *meshes[attachment.group])

    def _drive_animation(self, i: int):
        joint = self._articulation.joints[i]
        state_name, aim_name = ("distance", "aim_distance") if joint.prismatic else ("angle", "aim_angle")

        # weak: libuipc (C++) keeps the closure alive, a strong `self` would form an uncollectable cycle
        self_ref = weakref.ref(self)

        def animate(info: Animation.UpdateInfo):
            self = self_ref()
            if self is None:
                return
            edges = info.geo_slots()[0].geometry().edges()
            max_step = self._max_velocity[i] * self.uipc_sim.cfg.dt
            # a compliant drive has to keep its error under load: limit the speed of the aim instead of the joint
            start = self._aim[i] if self._stiffness[i] > 0.0 else self._q[i]
            self._aim[i] = start + np.clip(self._target[i] - start, -max_step, max_step)
            view(edges.find("driving/is_constrained"))[0] = 1
            state = edges.find(state_name).view()[0]
            view(edges.find(aim_name))[0] = state + self._aim[i] - self._q[i]

        return animate

    def _stitch(self, attachment: UipcRobotAttachment, carrier, carrier_slot, carrier_rest_slot):
        obj = attachment.uipc_object
        soft_mesh = obj.uipc_meshes[0]
        points = np.asarray(soft_mesh.positions().view()).reshape(-1, 3)
        link = self._articulation.links[self.find_bodies(attachment.body_name)[0][0]]
        attachment.attachment_points_idx = _near_hulls(points, link.collision_points, attachment.radius).astype(
            np.int32
        )

        group = f"stitch_{len(self.uipc_sim.uipc_objects)}_{obj.obj_id}"
        triangles = carrier.triangles().find(group) or carrier.triangles().create(group, np.int32(0))
        view(triangles)[:] = np.asarray(view(carrier.triangles().find(builtin.is_surf))).reshape(-1)
        vertices = soft_mesh.vertices().find(group) or soft_mesh.vertices().create(group, np.int32(0))
        selected = np.zeros(soft_mesh.vertices().size(), dtype=np.int32)
        selected[attachment.attachment_points_idx] = 1
        view(vertices)[:] = selected
        pairs = closest_vertex_triangle_pairs(soft_mesh, carrier, attachment.radius + 1e-5, "", group)
        if pairs.instances().size() == 0:
            raise RuntimeError(f"No vertex of {obj.cfg.prim_path} is close to the link '{attachment.body_name}'.")
        soft_slot, soft_rest_slot = self.uipc_sim.scene.geometries().find(obj.obj_id)
        stitch = SoftVertexTriangleStitch().create_geometry(
            (soft_slot, carrier_slot),
            (soft_rest_slot, carrier_rest_slot),
            pairs,
            ElasticModuli.youngs_poisson(attachment.youngs_modulus, 0.49),
            1e-4,
        )
        self.uipc_sim.scene.objects().create(f"{obj.cfg.prim_path}_robot_stitch").geometries().create(stitch)

    def _joint_transform(self, i: int, q: float) -> np.ndarray:
        """Motion of the child relative to the parent for joint position q, in the zero configuration frame."""
        joint = self._articulation.joints[i]
        T = np.eye(4)
        if joint.prismatic:
            T[:3, 3] = q * joint.axis
        else:
            x, y, z = joint.axis
            K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            T[:3, :3] = np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K
            T[:3, 3] = joint.anchor - T[:3, :3] @ joint.anchor
        return T

    def _forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        transforms = np.tile(np.eye(4), (self._articulation.num_groups, 1, 1))
        for i, joint in enumerate(self._articulation.joints):
            transforms[joint.child] = transforms[joint.parent] @ self._joint_transform(i, q[i])
        return transforms

    def _jacobian(self, body_idx: int) -> np.ndarray:
        """World jacobian (6, num_joints) of a link."""
        link = self._articulation.links[body_idx]
        position = (self._group_transforms[link.group] @ link.transform)[:3, 3]
        by_child = {joint.child: i for i, joint in enumerate(self._articulation.joints)}
        jacobian = np.zeros((6, self.num_joints))
        group = link.group
        while group in by_child:
            i = by_child[group]
            joint = self._articulation.joints[i]
            parent = self._group_transforms[joint.parent]
            axis = parent[:3, :3] @ joint.axis
            if joint.prismatic:
                jacobian[:3, i] = axis
            else:
                anchor = parent[:3, :3] @ joint.anchor + parent[:3, 3]
                jacobian[:3, i] = np.cross(axis, position - anchor)
                jacobian[3:, i] = axis
            group = joint.parent
        return jacobian

    def _post_step(self):
        """Reads the body transforms of the last step and derives the joint positions."""
        if not self._body_slots:
            return
        self._group_transforms = np.stack(
            [np.array(slot.geometry().transforms().view()[0]) for slot in self._body_slots]
        )
        self._q_previous = self._q.copy()
        for i, joint in enumerate(self._articulation.joints):
            relative = np.linalg.solve(self._group_transforms[joint.parent], self._group_transforms[joint.child])
            if joint.prismatic:
                self._q[i] = relative[:3, 3] @ joint.axis
            else:
                R = relative[:3, :3]
                sin = 0.5 * joint.axis @ np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
                angle = np.arctan2(sin, 0.5 * (np.trace(R) - 1.0))
                self._q[i] += (angle - self._q[i] + np.pi) % (2 * np.pi) - np.pi  # unwrap
        self.data.joint_pos = self._tensor(self._q)
        self._update_body_data()
        self._update_visuals()

    def _update_body_data(self):
        transforms = np.stack(
            [self._group_transforms[link.group] @ link.transform for link in self._articulation.links]
        )
        rotation = transforms[:, :3, :3] / np.linalg.norm(transforms[:, :3, :3], axis=1, keepdims=True)
        self.data.body_pos_w = self._tensor(transforms[:, :3, 3])
        self.data.body_quat_w = math_utils.quat_from_matrix(self._tensor(rotation))
        self._link_transforms = transforms

    def _setup_visuals(self):
        if not self.cfg.update_visuals:
            return
        self._fabric_stage = usdrt.Usd.Stage.Attach(omni.usd.get_context().get_stage_id())
        self._hierarchy = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(
            self._fabric_stage.GetFabricId(), self._fabric_stage.GetStageIdAsStageId()
        )
        self._link_paths = []
        for link in self._articulation.links:
            self._fabric_stage.GetPrimAtPath(usdrt.Sdf.Path(link.path))  # populate fabric
            self._link_paths.append(usdrt.Sdf.Path(link.path))

    def _update_visuals(self):
        if not self.cfg.update_visuals:
            return
        for path, transform in zip(self._link_paths, self._link_transforms):
            self._hierarchy.set_world_xform(path, usdrt.Gf.Matrix4d(*transform.T.reshape(-1).tolist()))
        self._hierarchy.update_world_xforms()


def _near_hulls(points: np.ndarray, meshes: list[np.ndarray], radius: float) -> np.ndarray:
    """Indices of the points within ``radius`` of (or inside) the convex hull of one of the meshes."""
    from scipy.spatial import ConvexHull

    distance = np.full(points.shape[0], np.inf)
    for mesh_points in meshes:
        equations = ConvexHull(mesh_points).equations  # outward unit normal n, offset d: n x + d <= 0 inside
        distance = np.minimum(distance, (points @ equations[:, :3].T + equations[:, 3]).max(axis=1))
    return np.flatnonzero(distance <= radius)
