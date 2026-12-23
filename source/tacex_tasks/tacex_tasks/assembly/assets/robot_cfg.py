# Copyright (c) 2022-2026, The TacEx Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: MIT
"""The NIST Factory Franka with the panda hand replaced by the GelSight Mini gripper (rigid gelpads)."""

from isaaclab.assets import ArticulationCfg
from isaaclab_tasks.contrib.nist import factory_assets_cfg as nist_assets

from tacex_assets import TACEX_ASSETS_DATA_DIR

GSMINI_USD_PATH = f"{TACEX_ASSETS_DATA_DIR}/Robots/Franka/GelSight_Mini/Gripper/physx_rigid_gelpads_flattened.usd"


_JOINT_FRICTION = {
    "panda_shoulder": {
        "panda_joint1": 1.25,
        "panda_joint2": 1.18,
        "panda_joint3": 0.59,
        "panda_joint4": 0.74,
    },
    "panda_forearm": {"panda_joint5": 0.86, "panda_joint6": 0.83, "panda_joint7": 0.51},
}
"""Friction of the arm joints [Nm], fitted to the real Panda with ``impedance_fit.py`` of TacEx-Sim2Real (one recording,
without franky's friction compensation). Without it, the elbow drifts in the nullspace of the impedance controller."""


def _with_gsmini(cfg: ArticulationCfg) -> ArticulationCfg:
    """Swap the asset of a NIST robot config. Solver, contact offset and gravity settings stay the NIST ones."""
    actuators = dict(cfg.actuators)
    # the light wrist joints need armature for the impedance controller at 200 Hz; the USD authors none
    for name in ("panda_shoulder", "panda_forearm"):
        actuators[name] = actuators[name].replace(armature=0.1, friction=_JOINT_FRICTION[name])
    if cfg is nist_assets.FRANKA_PANDA_PHYSX_CFG:
        # PhysX also has a friction for moving joints, without it the friction only holds joints at rest
        for name, friction in _JOINT_FRICTION.items():
            actuators[name] = actuators[name].replace(dynamic_friction=friction)
    # keep the finger armature of the USD (1.0), without it the fingers diverge under contact
    actuators["panda_hand"] = actuators["panda_hand"].replace(armature=None)
    init_state = cfg.init_state.replace(joint_pos={**cfg.init_state.joint_pos, "panda_finger_joint.*": 0.04})
    init_state.joint_pos.pop("panda_finger_joint2", None)
    return cfg.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=cfg.spawn.replace(
            usd_path=GSMINI_USD_PATH,
            # keep the rest offsets of the USD: the plate collider behind the gel, which limits the indentation to
            # 2.5 mm, relies on its 0.5 mm rest offset
            collision_props=cfg.spawn.collision_props.replace(rest_offset=None),
        ),
        actuators=actuators,
        init_state=init_state,
    )


GSMINI_PHYSX_CFG = _with_gsmini(nist_assets.FRANKA_PANDA_PHYSX_CFG)
GSMINI_NEWTON_CFG = _with_gsmini(nist_assets.FRANKA_PANDA_NEWTON_CFG)
