"""TacEx robot with UIPC objects (e.g., gelpads) that belong to the robot.

Requires ``tacex_uipc``, which is imported lazily: ``tacex`` works without it as long as this class is not used.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .tacex_robot import TacExRobot

if TYPE_CHECKING:
    from tacex_uipc import UipcObject
    from tacex_uipc.objects.constraints.uipc_carrier_attachment import UipcIsaacCarrierAttachmentsCfg

    from .tacex_uipc_robot_cfg import TacExUipcRobotCfg


class TacExUipcRobot(TacExRobot):
    """:class:`TacExRobot` that creates the UIPC objects of :attr:`TacExUipcRobotCfg.uipc_objects` with the robot.

    Writing the joint positions or the root pose into the simulation teleports the robot. The UIPC objects attached to
    it are then teleported along (see :meth:`reset_uipc_objects`), unless
    :attr:`TacExUipcRobotCfg.reset_uipc_objects_on_write` is disabled.
    """

    cfg: TacExUipcRobotCfg

    def __init__(self, cfg: TacExUipcRobotCfg) -> None:
        """Initialize the robot.

        The objects are added to ``UipcSim.instance()``, so the robot must be created after the ``UipcSim``
        (``UipcRLEnv`` creates it before ``_setup_scene``).
        """
        super().__init__(cfg)
        self._uipc_objects: dict[str, UipcObject] = {}
        self._coupling = None
        if cfg.uipc_objects:
            self._create_uipc_objects()
            if cfg.coupling is not None:
                # after the carriers, which are created by earlier pre setup callbacks
                next(iter(self._uipc_objects.values())).uipc_sim.add_pre_setup_callback(self._create_coupling)

    @property
    def uipc_objects(self) -> dict[str, UipcObject]:
        """UIPC objects that belong to the robot, by name (see :attr:`TacExUipcRobotCfg.uipc_objects`)."""
        return self._uipc_objects

    @property
    def coupling(self):
        """The :class:`UipcIsaacCoupling` of the robot (see :attr:`TacExUipcRobotCfg.coupling`), once UIPC is set up."""
        return self._coupling

    """
    Operations.
    """

    def reset_uipc_objects(self):
        """Teleports the UIPC objects attached to this robot to the robot's current pose.

        Applies to deformable objects attached to this robot, either with a :class:`UipcIsaacAttachmentsCfg`
        constraint or through a :class:`UipcIsaacCarrierAttachments` (the carrier is teleported too). They get their
        default (spawn) shape and zero velocity (see :meth:`UipcDeformableObject.write_default_state_to_sim`). Other
        objects are not changed. Does nothing before the simulation is started.

        Note: the objects are teleported, i.e. no collision detection happens. They must not intersect other objects.
        """
        if not self._uipc_objects:
            return
        from tacex_uipc import UipcDeformableObject, UipcIsaacAttachments

        for obj in self._uipc_objects.values():
            if not isinstance(obj, UipcDeformableObject):
                continue
            attachment = obj.carrier_attachment
            if attachment is None and isinstance(obj.constraint, UipcIsaacAttachments):
                attachment = obj.constraint
            if attachment is None or attachment.isaaclab_rigid_object is not self.articulation:
                continue
            if obj.is_initialized and attachment.is_initialized:
                obj.write_default_state_to_sim()
        if self._coupling is not None:
            self._coupling.reset()

    """
    Writers which teleport the robot.

    All of them need to be wrapped: inside the articulation they call each other, not the methods of this wrapper.
    """

    def write_joint_state_to_sim(self, *args, **kwargs):
        self._write_pose("write_joint_state_to_sim", *args, **kwargs)

    def write_root_state_to_sim(self, *args, **kwargs):
        self._write_pose("write_root_state_to_sim", *args, **kwargs)

    def write_root_com_state_to_sim(self, *args, **kwargs):
        self._write_pose("write_root_com_state_to_sim", *args, **kwargs)

    def write_root_link_state_to_sim(self, *args, **kwargs):
        self._write_pose("write_root_link_state_to_sim", *args, **kwargs)

    def write_joint_position_to_sim(self, *args, **kwargs):
        self._write_pose("write_joint_position_to_sim", *args, **kwargs)

    def write_joint_position_to_sim_index(self, *args, **kwargs):
        self._write_pose("write_joint_position_to_sim_index", *args, **kwargs)

    def write_joint_position_to_sim_mask(self, *args, **kwargs):
        self._write_pose("write_joint_position_to_sim_mask", *args, **kwargs)

    def write_root_pose_to_sim(self, *args, **kwargs):
        self._write_pose("write_root_pose_to_sim", *args, **kwargs)

    def write_root_pose_to_sim_index(self, *args, **kwargs):
        self._write_pose("write_root_pose_to_sim_index", *args, **kwargs)

    def write_root_pose_to_sim_mask(self, *args, **kwargs):
        self._write_pose("write_root_pose_to_sim_mask", *args, **kwargs)

    def write_root_link_pose_to_sim(self, *args, **kwargs):
        self._write_pose("write_root_link_pose_to_sim", *args, **kwargs)

    def write_root_link_pose_to_sim_index(self, *args, **kwargs):
        self._write_pose("write_root_link_pose_to_sim_index", *args, **kwargs)

    def write_root_link_pose_to_sim_mask(self, *args, **kwargs):
        self._write_pose("write_root_link_pose_to_sim_mask", *args, **kwargs)

    def write_root_com_pose_to_sim(self, *args, **kwargs):
        self._write_pose("write_root_com_pose_to_sim", *args, **kwargs)

    def write_root_com_pose_to_sim_index(self, *args, **kwargs):
        self._write_pose("write_root_com_pose_to_sim_index", *args, **kwargs)

    def write_root_com_pose_to_sim_mask(self, *args, **kwargs):
        self._write_pose("write_root_com_pose_to_sim_mask", *args, **kwargs)

    def _write_pose(self, writer: str, *args, **kwargs):
        """Calls the articulation's writer and teleports the UIPC objects along."""
        getattr(self.articulation, writer)(*args, **kwargs)
        if self.cfg.reset_uipc_objects_on_write:
            self.reset_uipc_objects()

    """
    Internal helper.
    """

    def _create_uipc_objects(self):
        from tacex_uipc import UipcDeformableObject, UipcIsaacAttachments, UipcIsaacAttachmentsCfg, UipcRigidObject
        from tacex_uipc.objects import UipcDeformableObjectCfg, UipcRigidObjectCfg
        from tacex_uipc.objects.constraints.uipc_carrier_attachment import UipcIsaacCarrierAttachmentsCfg

        # Robot prims exist after Articulation.__init__ (spawned), so attachments can be computed right away.
        for name, obj_cfg in self.cfg.uipc_objects.items():
            obj_cfg = obj_cfg.copy()
            if not obj_cfg.prim_path.startswith("/"):
                obj_cfg.prim_path = f"{self.cfg.prim_path}/{obj_cfg.prim_path}"
            constraint_cfg = obj_cfg.constraint_cfg
            if isinstance(constraint_cfg, (UipcIsaacAttachmentsCfg, UipcIsaacCarrierAttachmentsCfg)):
                if constraint_cfg.isaaclab_rigid_body_prim_path is None:
                    constraint_cfg.isaaclab_rigid_body_prim_path = self.cfg.prim_path

            if isinstance(obj_cfg, UipcDeformableObjectCfg):
                obj_type = UipcDeformableObject
            elif isinstance(obj_cfg, UipcRigidObjectCfg):
                obj_type = UipcRigidObject
            else:
                raise ValueError(f"Unsupported UIPC object cfg for '{name}': {type(obj_cfg)}")
            uipc_obj = obj_type(obj_cfg)
            # the attachment needs the articulation (see UipcIsaacAttachments._initialize_impl)
            if isinstance(uipc_obj.constraint, UipcIsaacAttachments):
                uipc_obj.constraint.isaaclab_rigid_object = self.articulation
            elif isinstance(constraint_cfg, UipcIsaacCarrierAttachmentsCfg):
                self._add_carrier_attachment(constraint_cfg, uipc_obj)
            self._uipc_objects[name] = uipc_obj

    def _create_coupling(self):
        from tacex_uipc import UipcIsaacAttachments
        from tacex_uipc.sim import UipcIsaacCoupling

        attachments = []
        for obj in self._uipc_objects.values():
            if obj.carrier_attachment is not None:
                attachments.append(obj.carrier_attachment)
            elif isinstance(obj.constraint, UipcIsaacAttachments):
                attachments.append(obj.constraint)
        uipc_sim = next(iter(self._uipc_objects.values())).uipc_sim
        self._coupling = UipcIsaacCoupling(uipc_sim, attachments, self.cfg.coupling)

    def _add_carrier_attachment(self, cfg: UipcIsaacCarrierAttachmentsCfg, uipc_obj: UipcObject):
        """Creates the carrier of the object when the UIPC sim is set up.

        The carrier has to be created after all other UIPC objects, also those created after the robot. It is
        accessible via ``uipc_obj.carrier_attachment`` afterwards.
        """
        from tacex_uipc.objects.constraints.uipc_carrier_attachment import UipcIsaacCarrierAttachments

        uipc_obj.uipc_sim.add_pre_setup_callback(
            lambda: UipcIsaacCarrierAttachments(cfg, uipc_obj, isaaclab_rigid_object=self.articulation)
        )
