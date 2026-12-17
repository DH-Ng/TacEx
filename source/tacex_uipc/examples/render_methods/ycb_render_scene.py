"""A scene of textured YCB objects which mixes UIPC rigid/deformable bodies and rendering methods.

Rigid and soft objects fall onto a row of soft ones. All of them keep their original textured USD mesh, each with the
rendering method that suits its simulation mesh (see ``ycb_render_methods.py`` for a comparison of the methods).

.. code-block:: bash

    # Usage (from the tacex_uipc directory)
    isaaclab -p ./examples/render_methods/ycb_render_scene.py
    isaaclab -p ./examples/render_methods/ycb_render_scene.py --show_sim_mesh
    # without GUI: save images
    isaaclab -p ./examples/render_methods/ycb_render_scene.py --headless --num_steps 100 --save_dir ./logs/ycb_render_scene
"""

"""Launch Isaac Sim Simulator first."""
import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Textured YCB objects simulated with UIPC.")
parser.add_argument("--show_sim_mesh", action="store_true", help="Show the simulation meshes.")
parser.add_argument("--num_steps", type=int, default=0, help="Stop after this many steps. 0: run until closed.")
parser.add_argument("--reset_every", type=int, default=300, help="Replay the drop every N steps. 0: never.")
parser.add_argument("--save_dir", default=None, help="Save images of an offscreen camera into this directory.")
parser.add_argument("--save_every", type=int, default=50, help="Steps between saved images.")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # needed for the offscreen camera and for `omni.ui`, which tacex_uipc imports
# with RTX's asynchronous geometry processing (UJITSO), the deforming meshes sometimes make the whole image empty
args_cli.kit_args = f"{args_cli.kit_args} --/UJITSO/geometry=false --/UJITSO/enabled=false"

simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, args_cli))
import omni.kit.app

simulation_app = omni.kit.app.get_app()

"""Rest everything follows."""
from ycb_render_utils import ImageRecorder, design_scene, reset_objects, spawn_ycb

import isaaclab.sim as sim_utils

from tacex_uipc import UipcSim, UipcSimCfg

DT = 0.01

# (object, render method, rigid, position (x, y), clearance to the ground)
SCENE = [
    # bottom row: soft objects
    ("foam_brick", "surface", False, (-0.2, 0.0), 0.005),
    ("meat_can", "tetrahedral", False, (0.0, 0.0), 0.005),
    ("sugar_box", "tetrahedral", False, (0.2, 0.0), 0.005),
    # falling onto them
    ("tuna_can", "surface", True, (-0.2, 0.0), 0.14),
    ("banana", "surface", False, (0.0, 0.0), 0.18),
    ("soup_can", "tetrahedral", True, (0.2, 0.0), 0.27),
]


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT))
    design_scene()
    eye, target = (0.15, -0.65, 0.4), (0.0, 0.0, 0.1)
    recorder = ImageRecorder(args_cli.save_dir, eye, target) if args_cli.save_dir else None
    uipc_sim = UipcSim(UipcSimCfg(dt=DT, ground_height=0.0, contact=UipcSimCfg.Contact(d_hat=1e-3)))

    objects = []
    for name, method, rigid, pos, clearance in SCENE:
        objects.append(
            spawn_ycb(
                f"/World/{name}",
                name,
                method,
                pos=pos,
                clearance=clearance,
                rigid=rigid,
                youngs_modulus=0.05,
                show_sim_mesh=args_cli.show_sim_mesh,
            )
        )

    uipc_sim.setup_sim()
    sim.reset()

    sim.set_camera_view(eye, target)
    print("[INFO]: Setup complete.", flush=True)

    if recorder:
        recorder.save(sim, "step_0000")

    step = 0
    while simulation_app.is_running() and (args_cli.num_steps == 0 or step < args_cli.num_steps):
        if not sim.is_playing():
            sim.render()
            continue
        sim.step()  # also steps uipc and updates the render meshes
        step += 1

        if recorder and step % args_cli.save_every == 0:
            recorder.save(sim, f"step_{step:04d}")
        if args_cli.reset_every and step % args_cli.reset_every == 0:
            reset_objects(uipc_sim, objects)


if __name__ == "__main__":
    main()
    simulation.close()
