"""``UipcIsaacCoupling`` without UIPC: the attachment is replaced by a prescribed force on a rigid body.

Run with the Isaac Lab python:
    python -m pytest source/tacex_uipc/test/attachment/test_coupling.py -v
"""

import debug_vis_helper as dv

simulation_app = dv.launch_app()  # headless, or the GUI with TACEX_TEST_DEBUG_VIS=1 (see debug_vis_helper.py)

"""Rest everything follows."""

from types import SimpleNamespace

import numpy as np
import pytest

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg

from tacex_uipc.sim import UipcIsaacCoupling, UipcIsaacCouplingCfg
from tacex_uipc.sim.coupling import _HealthMonitor

DT = 0.01
MASS = 0.05
GRAVITY = 9.81
STEPS = 100


class ConstantForce:
    """Stands in for an attachment: a constant upward force."""

    is_initialized = True
    rigid_body_id = None

    def __init__(self, body: RigidObject, force: float):
        self.isaaclab_rigid_object = body
        self.force = force

    def compute_reaction_wrench(self):
        return np.array([0.0, 0.0, self.force]), np.zeros(3)

    def reset_reaction_wrench(self):
        pass


@pytest.fixture(scope="module")
def result():
    """One body carried by its weight, one pushed with a force above the limit."""
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cuda"))
    uipc_sim = SimpleNamespace(cfg=SimpleNamespace(dt=DT), add_post_step_callback=lambda callback: None)
    cases = {"carried": (MASS * GRAVITY, 50.0), "clipped": (3.0, 1.0)}  # force, max_force
    bodies, couplings = {}, {}
    for i, (name, (force, max_force)) in enumerate(cases.items()):
        bodies[name] = RigidObject(
            RigidObjectCfg(
                prim_path=f"/World/Body_{name}",
                spawn=sim_utils.CuboidCfg(
                    size=(0.05, 0.05, 0.05),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=MASS),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3 * i, 0.0, 0.5)),
            )
        )
        cfg = UipcIsaacCouplingCfg(smoothing=1.0, max_force=max_force)
        couplings[name] = UipcIsaacCoupling(uipc_sim, [ConstantForce(bodies[name], force)], cfg)
    flag = sim.cfg.physx.enable_external_forces_every_iteration
    scene_prim = sim.stage.GetPrimAtPath(sim.cfg.physics_prim_path)
    flag &= bool(scene_prim.GetAttribute("physxScene:enableExternalForcesEveryIteration").Get())
    sim.reset()

    # `reset` steps the physics without the forces: put the bodies back, at rest
    for name, body in bodies.items():
        body.write_root_pose_to_sim(body.data.default_root_state[:, :7])
        body.write_root_velocity_to_sim(body.data.default_root_state[:, 7:])
        body.reset()
        couplings[name].step()
    for _ in range(STEPS):
        for name, body in bodies.items():
            body.write_data_to_sim()
        sim.step(render=False)
        for name, body in bodies.items():
            body.update(DT)
            couplings[name].step()
    return {
        "flag": flag,
        "height": {name: body.data.root_pos_w[0, 2].item() for name, body in bodies.items()},
        "wrench": {name: coupling.wrenches[0].copy() for name, coupling in couplings.items()},
        "warned": {name: coupling._health.warned for name, coupling in couplings.items()},
    }


def test_enables_external_forces_every_iteration(result):
    assert result["flag"]


def test_force_is_applied(result):
    assert abs(result["height"]["carried"] - 0.5) < 1e-3
    assert not result["warned"]["carried"]


def test_force_limit(result):
    assert np.isclose(np.linalg.norm(result["wrench"]["clipped"][:3]), 1.0)
    assert result["warned"]["clipped"] == {"max_force"}


def test_oscillation_detection():
    steps = np.arange(20)
    assert _HealthMonitor.oscillates(10.0 + 3.0 * (-1.0) ** steps)
    assert not _HealthMonitor.oscillates(10.0 + 0.05 * (-1.0) ** steps)  # noise
    assert not _HealthMonitor.oscillates(1.0 * steps)  # ramp


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
