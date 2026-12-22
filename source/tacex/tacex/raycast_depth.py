# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""Depth image of a GelSight sensor camera by ray casting against the Newton model, without Kit/RTX.

Rigid shapes move with their body, deformable meshes are refit from the particle positions on every render. Depth is the
distance to the image plane, rays without a hit report the far clipping plane (like the RTX sensor camera).
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace
from typing import Literal

import newton
import numpy as np
import warp as wp

Surface = Literal["object", "soft_gelpad"]

logger = logging.getLogger(__name__)

# cosine of the largest angle between the camera axis and the normal of a face which the surface "soft_gelpad" sees:
# leaves out the sides and the back of a gelpad, keeps a dome and the walls of an indentation up to 78 degrees
_MIN_FACING = 0.2
# largest share of pixels which may differ from casting against all faces, e.g. rays which leave a pad through its side
_MAX_DIFFERING_PIXELS = 1.0e-3


# tessellation of the primitive shapes from their scale, along the z axis like the shapes of Newton
_PRIMITIVES = {
    int(newton.GeoType.BOX): lambda s: newton.Mesh.create_box(*s, compute_inertia=False),
    int(newton.GeoType.SPHERE): lambda s: newton.Mesh.create_sphere(
        s[0], num_latitudes=64, num_longitudes=64, compute_inertia=False
    ),
    int(newton.GeoType.ELLIPSOID): lambda s: newton.Mesh.create_ellipsoid(
        *s, num_latitudes=64, num_longitudes=64, compute_inertia=False
    ),
    int(newton.GeoType.CAPSULE): lambda s: newton.Mesh.create_capsule(
        s[0], s[1], up_axis=newton.Axis.Z, compute_inertia=False
    ),
    int(newton.GeoType.CYLINDER): lambda s: newton.Mesh.create_cylinder(
        s[0], s[1], up_axis=newton.Axis.Z, segments=128, barrel_radius=s[2], compute_inertia=False
    ),
    int(newton.GeoType.CONE): lambda s: newton.Mesh.create_cone(
        s[0], s[1], up_axis=newton.Axis.Z, segments=128, compute_inertia=False
    ),
}


@wp.kernel
def _cull(
    camera_pose: wp.array(dtype=wp.transform),
    camera_body: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    mesh: wp.array2d(dtype=wp.uint64),
    mesh_body: wp.array2d(dtype=wp.int32),
    mesh_pose: wp.array2d(dtype=wp.transform),
    mesh_sphere: wp.array2d(dtype=wp.vec4),
    tan_half: wp.vec2,
    near: float,
    far: float,
    visible: wp.array2d(dtype=wp.int32),
    num_visible: wp.array(dtype=wp.int32),
):
    """Lists the meshes of each env whose bounding sphere reaches into the view of its camera."""
    env = wp.tid()
    world_to_camera = wp.transform_inverse(wp.transform_multiply(body_q[camera_body[env]], camera_pose[env]))
    count = int(0)
    for i in range(mesh.shape[1]):
        if mesh[env, i] == 0:
            continue
        sphere = mesh_sphere[env, i]
        radius = sphere[3]
        # negative radius: unknown bounds, always cast
        if radius >= 0.0:
            pose = mesh_pose[env, i]
            if mesh_body[env, i] >= 0:
                pose = wp.transform_multiply(body_q[mesh_body[env, i]], pose)
            center = wp.transform_point(pose, wp.vec3(sphere[0], sphere[1], sphere[2]))
            center = wp.transform_point(world_to_camera, center)
            distance = -center[2]
            if distance + radius < near or distance - radius > far:
                continue
            if wp.abs(center[0]) - tan_half[0] * distance > radius * wp.sqrt(1.0 + tan_half[0] * tan_half[0]):
                continue
            if wp.abs(center[1]) - tan_half[1] * distance > radius * wp.sqrt(1.0 + tan_half[1] * tan_half[1]):
                continue
        visible[env, count] = i
        count += 1
    num_visible[env] = count


@wp.kernel
def _raycast(
    camera_pose: wp.array(dtype=wp.transform),
    camera_body: wp.array(dtype=wp.int32),
    body_q: wp.array(dtype=wp.transform),
    mesh: wp.array2d(dtype=wp.uint64),
    mesh_body: wp.array2d(dtype=wp.int32),
    mesh_pose: wp.array2d(dtype=wp.transform),
    mesh_scale: wp.array2d(dtype=wp.vec3),
    mesh_sign: wp.array2d(dtype=wp.float32),
    mesh_group: wp.array2d(dtype=wp.int32),
    visible: wp.array2d(dtype=wp.int32),
    num_visible: wp.array(dtype=wp.int32),
    tan_half: wp.vec2,
    near: float,
    far: float,
    depth: wp.array4d(dtype=wp.float32),
):
    env, row, col = wp.tid()
    height, width = depth.shape[1], depth.shape[2]
    # OpenGL camera convention: looks along -z, +y is up (image row 0)
    ray = wp.vec3(
        (2.0 * (float(col) + 0.5) / float(width) - 1.0) * tan_half[0],
        (1.0 - 2.0 * (float(row) + 0.5) / float(height)) * tan_half[1],
        -1.0,
    )
    camera = wp.transform_multiply(body_q[camera_body[env]], camera_pose[env])
    # not normalized, so that the ray parameter is the distance to the image plane
    direction = wp.transform_vector(camera, ray)
    origin = wp.transform_get_translation(camera)

    closest = far
    for k in range(num_visible[env]):
        i = visible[env, k]
        pose = mesh_pose[env, i]
        if mesh_body[env, i] >= 0:
            pose = wp.transform_multiply(body_q[mesh_body[env, i]], pose)
        inverse = wp.transform_inverse(pose)
        scale = mesh_scale[env, i]
        local_direction = wp.cw_div(wp.transform_vector(inverse, direction), scale)
        local_origin = wp.cw_div(wp.transform_point(inverse, origin), scale) + near * local_direction
        length = wp.length(local_direction)
        unit = local_direction / length
        travelled = float(0.0)
        root = -1
        if mesh_group[env, i] >= 0:
            root = wp.mesh_get_group_root(mesh[env, i], mesh_group[env, i])
        # skip hits on the side of the surface which is not looked for (sign 0: either side)
        for _ in range(4):
            query = wp.mesh_query_ray(
                mesh[env, i], local_origin + travelled * unit, unit, (closest - near) * length, root
            )
            if not query.result:
                break
            travelled += query.t
            distance = near + travelled / length
            if distance >= closest:
                break
            if mesh_sign[env, i] == 0.0 or mesh_sign[env, i] * wp.dot(query.normal, unit) < 0.0:
                closest = distance
                break
            travelled += 1.0e-6 * length
    depth[env, row, col, 0] = closest


def _sensing_faces(points: np.ndarray, triangles: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Mask of the gelpad triangles whose outward normal points away from the camera, which looks along ``forward``.

    These are the faces which the surface "soft_gelpad" sees from behind, also on a domed gelpad.
    """
    a, b, c = (points[triangles[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    return normals @ forward > _MIN_FACING * np.linalg.norm(normals, axis=1)


@wp.kernel
def _subtract_rest(rest: wp.array4d(dtype=wp.float32), far: float, depth: wp.array4d(dtype=wp.float32)):
    env, row, col, channel = wp.tid()
    if depth[env, row, col, channel] < far:
        depth[env, row, col, channel] = wp.min(depth[env, row, col, channel] - rest[env, row, col, channel], far)


class RaycastDepth:
    """Renders the depth images of one sensor in all envs, shape (num_envs, height, width, 1) in meters."""

    def __init__(
        self,
        model: newton.Model,
        camera_bodies: list[int],
        camera_offset: wp.transform,
        resolution: tuple[int, int],
        view_size: tuple[float, float],
        view_distance: float,
        clipping_range: tuple[float, float],
        surface: Surface = "object",
        ignore_expr: str | None = None,
        deformables: dict[str, tuple] | None = None,
    ):
        """
        Args:
            model: Newton model.
            camera_bodies: Index of the sensor body of each env.
            camera_offset: Pose of the camera in the sensor body (OpenGL convention).
            resolution: Image size (width, height).
            view_size: Width and height [m] of the view at ``view_distance`` [m].
            clipping_range: Near and far plane [m].
            surface: What the camera sees. "object": rigid shapes and deformables, i.e. what presses into a rigid
                gelpad. "soft_gelpad": the inner side of the deformables, i.e. the surface of a simulated
                gelpad seen from behind.
            ignore_expr: Regex of the labels of bodies, shapes or deformables the camera does not see. Deformables
                are only ignored by the surface "object".
            deformables: Particle range (start, count, ...) of each deformable by its label, as
                ``NewtonBackend.deformable_ranges`` of Isaac Lab. Needed to ignore deformables, e.g. a soft gelpad.
        """
        if surface not in ("object", "soft_gelpad"):
            raise ValueError(f"surface must be 'object' or 'soft_gelpad', got '{surface}'.")
        self.model = model
        self.device = model.device
        self.num_envs = len(camera_bodies)
        self.near, self.far = clipping_range
        self.tan_half = wp.vec2(view_size[0] / 2 / view_distance, view_size[1] / 2 / view_distance)
        width, height = resolution
        self.depth = wp.zeros((self.num_envs, height, width, 1), dtype=wp.float32, device=self.device)
        self._camera_body = wp.array(camera_bodies, dtype=wp.int32, device=self.device)
        self._camera_pose = wp.array([camera_offset] * self.num_envs, dtype=wp.transform, device=self.device)
        self.surface = surface
        self._view_distance = view_distance
        # offset of the resting gelpad surface from a flat one, see capture_rest_depth
        self._rest: wp.array | None = None
        # deformables of all envs in one mesh with a group per env, so that it is refit only once
        self._soft: wp.Mesh | None = None
        self._soft_particles: wp.array | None = None
        # keeps the meshes created here alive
        self._meshes: list = []
        # whether the next render shall reduce the gelpads to their sensing faces, see _keep_sensing_faces
        self._select_faces = False

        body_world = model.body_world.numpy() if model.body_count else np.zeros(0, int)
        worlds = [int(body_world[body]) for body in camera_bodies]
        entries: list[list[tuple]] = [[] for _ in worlds]
        if surface == "object":
            self._add_shapes(entries, worlds, ignore_expr)
        # like the RTX camera, "object" sees both sides of a surface, e.g. the inside of an object cut by the near plane
        if surface == "soft_gelpad":
            self._add_deformables(entries, worlds, -1.0, None, None)
            self._select_faces = self._soft is not None
        else:
            self._add_deformables(entries, worlds, 0.0, ignore_expr, deformables)

        count = max(1, max(len(e) for e in entries))
        empty = (0, -1, wp.transform_identity(), (1.0, 1.0, 1.0), 1.0, -1, (0.0, 0.0, 0.0, -1.0))
        entries = [e + [empty] * (count - len(e)) for e in entries]
        columns = [[[entry[i] for entry in env] for env in entries] for i in range(7)]
        dtypes = (wp.uint64, wp.int32, wp.transform, wp.vec3, wp.float32, wp.int32, wp.vec4)
        *table, self._spheres = [wp.array(c, dtype=d, device=self.device) for c, d in zip(columns, dtypes, strict=True)]
        self._table = table
        self._visible = wp.zeros((self.num_envs, count), dtype=wp.int32, device=self.device)
        self._num_visible = wp.zeros(self.num_envs, dtype=wp.int32, device=self.device)

    def _add_shapes(self, entries, worlds, ignore_expr):
        model = self.model
        if not model.shape_count:
            return
        ignore = None if ignore_expr is None else re.compile(ignore_expr)
        types, bodies = model.shape_type.numpy(), model.shape_body.numpy()
        shape_world, flags = model.shape_world.numpy(), model.shape_flags.numpy()
        poses, scales = model.shape_transform.numpy(), model.shape_scale.numpy()

        def ignored(shape: int) -> bool:
            labels = [model.shape_label[shape]]
            if bodies[shape] >= 0:
                labels.append(model.body_label[bodies[shape]])
            return ignore is not None and any(ignore.search(label) for label in labels)

        # a body is seen through its visual shapes, and through its colliders only if it has none
        collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
        visible = int(newton.ShapeFlags.VISIBLE)
        visual_bodies = {
            int(body)
            for shape, (body, flag) in enumerate(zip(bodies, flags, strict=True))
            if flag & visible and not flag & collide and not ignored(shape)
        }
        primitives: dict[tuple, wp.Mesh] = {}
        for shape in range(model.shape_count):
            body, kind = int(bodies[shape]), int(types[shape])
            if body in visual_bodies and body >= 0 and flags[shape] & collide:
                continue
            if not flags[shape] & (visible | collide) or ignored(shape):
                continue
            scale = tuple(float(s) for s in scales[shape])
            if kind in (int(newton.GeoType.MESH), int(newton.GeoType.CONVEX_MESH)):
                source = model.shape_source[shape]
                key = (id(source),)
                if key not in primitives:
                    primitives[key] = self._mesh(source.vertices, source.indices)
                mesh = primitives[key]
            elif kind in _PRIMITIVES:
                key = (kind, scale)
                if key not in primitives:
                    source = _PRIMITIVES[kind](scale)
                    primitives[key] = self._mesh(source.vertices, source.indices)
                mesh, scale = primitives[key], (1.0, 1.0, 1.0)
            else:
                # the gel never touches ground planes
                if kind != int(newton.GeoType.PLANE):
                    logger.warning(
                        "Ray cast depth does not see shape '%s' of type %s.",
                        model.shape_label[shape],
                        newton.GeoType(kind).name,
                    )
                continue
            # bounding sphere in the shape frame
            points = mesh.points.numpy() * np.asarray(scale)
            center = (points.min(axis=0) + points.max(axis=0)) / 2
            radius = float(np.linalg.norm(points - center, axis=1).max())
            entry = (mesh.id, body, wp.transform(*poses[shape]), scale, 0.0, -1, (*center.tolist(), radius))
            for env, world in enumerate(worlds):
                if shape_world[shape] in (world, -1):
                    entries[env].append(entry)

    def _add_deformables(self, entries, worlds, sign, ignore_expr, deformables):
        model = self.model
        if not model.particle_count or model.tri_indices is None or not model.tri_count:
            return
        triangles = model.tri_indices.numpy().reshape(-1, 3)
        if ignore_expr is not None and deformables:
            hidden = np.zeros(model.particle_count, bool)
            for label, (start, count, *_) in deformables.items():
                if re.search(ignore_expr, label):
                    hidden[start : start + count] = True
            triangles = triangles[~hidden[triangles[:, 0]]]
        particle_world = model.particle_world.numpy()
        particles, indices, groups, offset = [], [], [], 0
        for env, world in enumerate(worlds):
            own = triangles[np.isin(particle_world[triangles[:, 0]], (world, -1))]
            if not len(own):
                continue
            used, local = np.unique(own, return_inverse=True)
            particles.append(used)
            indices.append(local.reshape(-1) + offset)
            groups.append(np.full(len(own), env))
            offset += len(used)
        if not particles:
            return
        self._soft_particles = wp.array(np.concatenate(particles), dtype=wp.int32, device=self.device)
        # triangles as indices into the points of the mesh, and the env of each
        self._soft_triangles = np.concatenate(indices).reshape(-1, 3)
        self._soft_groups = np.concatenate(groups)
        self._soft = self._mesh(
            model.particle_q.numpy()[self._soft_particles.numpy()], self._soft_triangles, self._soft_groups
        )
        for env in np.unique(np.concatenate(groups)):
            bounds = (0.0, 0.0, 0.0, -1.0)
            entries[env].append((self._soft.id, -1, wp.transform_identity(), (1.0, 1.0, 1.0), sign, int(env), bounds))

    def _mesh(self, vertices, indices, groups=None) -> wp.Mesh:
        mesh = wp.Mesh(
            points=wp.array(np.asarray(vertices), dtype=wp.vec3, device=self.device),
            indices=wp.array(np.asarray(indices).reshape(-1), dtype=wp.int32, device=self.device),
            groups=None if groups is None else wp.array(groups, dtype=wp.int32, device=self.device),
        )
        self._meshes.append(mesh)
        return mesh

    def render(self, state: newton.State) -> wp.array:
        if self._soft is not None:
            wp.copy(self._soft.points, wp.indexedarray(state.particle_q, [self._soft_particles]))
            self._soft.refit()
        self._cast(state)
        if self._select_faces:
            self._keep_sensing_faces(state)
        if self._rest is not None:
            wp.launch(
                _subtract_rest,
                self.depth.shape,
                inputs=[self._rest, self.far],
                outputs=[self.depth],
                device=self.device,
            )
        return self.depth

    def _cast(self, state: newton.State):
        wp.launch(
            _cull,
            dim=self.num_envs,
            inputs=[self._camera_pose, self._camera_body, state.body_q, *self._table[:3], self._spheres]
            + [self.tan_half, self.near, self.far],
            outputs=[self._visible, self._num_visible],
            device=self.device,
        )
        wp.launch(
            _raycast,
            dim=self.depth.shape[:3],
            inputs=[self._camera_pose, self._camera_body, state.body_q, *self._table, self._visible, self._num_visible]
            + [self.tan_half, self.near, self.far],
            outputs=[self.depth],
            device=self.device,
        )

    def _keep_sensing_faces(self, state: newton.State):
        """Rebuilds the gelpad mesh from the faces which look away from the camera, so that a ray hits the sensing face
        directly instead of passing the back face first.

        Which faces these are is taken from the state of the first render which sees a gelpad (the rest pose of the
        model need not fit the gelpads to their sensors). The depth of all faces in ``self.depth`` is the reference: if
        the sensing faces alone give another one, all faces are kept.
        """
        full = self.depth.numpy().copy()
        if not (full < self.far).any():
            return
        self._select_faces = False
        body_q = state.body_q.numpy()
        offsets = self._camera_pose.numpy()
        points = self._soft.points.numpy()
        keep = np.zeros(len(self._soft_triangles), bool)
        for env, body in enumerate(self._camera_body.numpy()):
            pose = wp.transform_multiply(wp.transform(*body_q[body]), wp.transform(*offsets[env]))
            forward = np.array(wp.quat_rotate(wp.transform_get_rotation(pose), wp.vec3(0.0, 0.0, -1.0)))
            own = self._soft_groups == env
            keep[own] = _sensing_faces(points, self._soft_triangles[own], forward)

        all_faces = self._soft
        if keep.any():
            self._set_soft_mesh(self._mesh(points, self._soft_triangles[keep], self._soft_groups[keep]))
            self._cast(state)
        differing = (np.abs(self.depth.numpy() - full) > 1.0e-6).mean()
        if not keep.any() or differing > _MAX_DIFFERING_PIXELS:
            logger.warning("Ray cast depth casts against all gelpad faces, the sensing faces alone give other depths.")
            self._set_soft_mesh(all_faces)
            self.depth.assign(full)

    def _set_soft_mesh(self, mesh: wp.Mesh):
        table = self._table[0].numpy()
        table[table == self._soft.id] = mesh.id
        self._table[0].assign(table)
        self._soft = mesh

    def capture_rest_depth(self, state: newton.State):
        """Takes the current surface of the soft gelpads as the undeformed one ("soft_gelpad" only).

        The optical simulations assume a flat gelpad, whose surface is at ``view_distance``. Call this while nothing
        touches the gelpads: later renders give the flat surface there, and only deformations deviate from it. This
        removes e.g. a domed shape of the pads.
        """
        if self.surface != "soft_gelpad":
            raise RuntimeError("The rest depth only exists for the surface 'soft_gelpad'.")
        self._rest = None
        depth = wp.to_torch(self.render(state))
        rest = (depth - self._view_distance).where(depth < self.far, depth.new_zeros(()))
        self._rest = wp.from_torch(rest.clone(), dtype=wp.float32)


class RaycastCamera:
    """:class:`RaycastDepth` with the part of the interface of Isaac Lab's ``Camera`` which the sensor uses."""

    def __init__(self, sensor_cfg, camera_cfg, prim_path: str, num_envs: int, device: str):
        self.cfg = camera_cfg
        self._sensor_cfg = sensor_cfg
        self._prim_path = prim_path
        self._num_envs = num_envs
        self._device = device
        self._raycast: RaycastDepth | None = None
        self.data = SimpleNamespace(output={})

    def _initialize_impl(self):
        from isaaclab_newton.physics import NewtonManager

        if "rgb" in self.cfg.data_types:
            raise RuntimeError("Ray cast depth does not render camera RGB images.")

        self._manager = NewtonManager
        model = NewtonManager.get_model()
        if model is None:
            raise RuntimeError("Ray cast depth (SensorCameraCfg.raycast_surface) needs Newton physics.")
        pattern = re.compile(self._prim_path)
        bodies = [i for i, label in enumerate(model.body_label) if pattern.fullmatch(label)]
        if len(bodies) != self._num_envs:
            raise RuntimeError(f"Found {len(bodies)} bodies for '{self._prim_path}', expected {self._num_envs}.")
        cfg = self._sensor_cfg.sensor_camera_cfg
        self._raycast = RaycastDepth(
            model,
            bodies,
            wp.transform(cfg.camera_pos_offset, cfg.camera_rot_offset),
            cfg.resolution,
            (cfg.view_width_m, cfg.view_height_m),
            self._sensor_cfg.get_gel_surface_to_camera_distance_m(),
            cfg.clipping_range_m,
            cfg.raycast_surface,
            cfg.raycast_ignore_expr,
            NewtonManager.backend.deformable_ranges,
        )
        self.data.output["depth"] = SimpleNamespace(torch=wp.to_torch(self._raycast.depth).to(self._device))

    def update(self, dt: float, force_recompute: bool = False):
        # body poses of envs which were reset are only computed with the next step otherwise
        self._manager.forward()
        depth = self._raycast.render(self._manager.get_state_0())
        self.data.output["depth"].torch = wp.to_torch(depth).to(self._device)

    def capture_rest_depth(self):
        """See :meth:`RaycastDepth.capture_rest_depth`."""
        self._manager.forward()
        self._raycast.capture_rest_depth(self._manager.get_state_0())

    def reset(self, env_ids=None):
        pass
