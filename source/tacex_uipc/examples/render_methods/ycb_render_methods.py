"""Compares the rendering methods of UIPC objects side by side with a textured YCB object.

The same object is spawned once per method and dropped onto the ground. From left to right (order of ``--methods``):

- ``tet_surface``: the surface of the tet mesh replaces the USD mesh. The texture is broken, since the UVs belong to
  the original topology.
- ``surface``: fTetWild tet mesh for the simulation, the original textured mesh is rendered ("surface" mapping).
- ``tetrahedral``: coarse voxel tet cage for the simulation, the original textured mesh is rendered
  ("tetrahedral" mapping).
- ``deformation``: like ``tetrahedral``, colored by the elastic energy density.

.. code-block:: bash

    # Usage (from the tacex_uipc directory)
    isaaclab -p ./examples/render_methods/ycb_render_methods.py
    isaaclab -p ./examples/render_methods/ycb_render_methods.py --object mustard_bottle --show_sim_mesh
    # without GUI: save images
    isaaclab -p ./examples/render_methods/ycb_render_methods.py --headless --num_steps 100 --save_dir ./logs/ycb_render_methods
"""

"""Launch Isaac Sim Simulator first."""
import argparse
import contextlib

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Compare UIPC rendering methods with a textured YCB object.")
parser.add_argument(
    "--object",
    default="cracker_box",
    choices=["cracker_box", "sugar_box", "soup_can", "mustard_bottle", "tuna_can", "meat_can", "banana", "foam_brick"],
    help="YCB object.",
)
parser.add_argument(
    "--methods",
    nargs="+",
    default=["tet_surface", "surface", "tetrahedral", "deformation"],
    choices=["tet_surface", "surface", "tetrahedral", "deformation"],
    help="Rendering methods, shown from left to right.",
)
parser.add_argument("--show_sim_mesh", action="store_true", help="Show the simulation meshes.")
parser.add_argument("--youngs_modulus", type=float, default=0.05, help="Young's modulus in MPa.")
parser.add_argument("--voxel_resolution", type=int, default=10, help="Voxels along the longest axis of the cages.")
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
from ycb_render_utils import (
    RENDER_METHODS,
    YCB_HALF_EXTENTS,
    ImageRecorder,
    design_scene,
    reset_objects,
    spawn_ycb,
)

import isaaclab.sim as sim_utils

from tacex_uipc import UipcSim, UipcSimCfg

DT = 0.01


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT))
    design_scene()
    uipc_sim = UipcSim(UipcSimCfg(dt=DT, ground_height=0.0, contact=UipcSimCfg.Contact(d_hat=1e-3)))

    # one object per method, next to each other along x
    half_x, half_y, _ = YCB_HALF_EXTENTS[args_cli.object][1]
    spacing = 2.0 * half_x + 0.1

    # camera in front of the row, far enough to see all objects
    width = spacing * len(args_cli.methods)
    target = (0.0, 0.0, half_y)
    eye = (0.0, -(width + 0.3), half_y + 0.35 * width + 0.1)
    recorder = ImageRecorder(args_cli.save_dir, eye, target) if args_cli.save_dir else None

    objects = []
    for i, method in enumerate(args_cli.methods):
        x = (i - (len(args_cli.methods) - 1) / 2) * spacing
        objects.append(
            spawn_ycb(
                f"/World/{method}",
                args_cli.object,
                method,
                pos=(x, 0.0),
                youngs_modulus=args_cli.youngs_modulus,
                voxel_resolution=args_cli.voxel_resolution,
                show_sim_mesh=args_cli.show_sim_mesh,
            )
        )

    uipc_sim.setup_sim()
    sim.reset()

    sim.set_camera_view(eye, target)

    print("[INFO]: Rendering methods from left to right:")
    for method in args_cli.methods:
        print(f"  - {method}: {RENDER_METHODS[method]}")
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
