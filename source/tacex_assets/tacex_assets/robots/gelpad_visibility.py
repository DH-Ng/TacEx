"""Show or hide the gelpad meshes of the rigid GelSight robot assets.

The gelpad meshes are hidden in the assets, because they must not appear in the images of the tactile sensor camera.
Hidden meshes are still simulated (collisions are not affected). To look at them, e.g. when debugging contacts, call
:func:`set_gelpad_visibility` after the robot is spawned (or use the eye icon in the Stage panel):

.. code-block:: python

    from tacex_assets import set_gelpad_visibility

    set_gelpad_visibility(env.cfg.robot.prim_path, visible=True)

Do not show the pads while the tactile sensor camera runs: the meshes then show up in the tactile depth.
"""

from __future__ import annotations


def set_gelpad_visibility(robot_prim_path: str, visible: bool = True) -> None:
    """Shows or hides the gelpad meshes of spawned rigid GelSight robots. Can be called while the simulation runs.

    Args:
        robot_prim_path: Prim path (regex) of the robots, e.g. ``robot_cfg.prim_path``.
        visible: Whether the gelpads are drawn.
    """
    # pxr must not be imported before the simulation app is launched
    from pxr import Usd, UsdGeom

    import isaaclab.sim as sim_utils

    visibility = UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible
    for robot in sim_utils.find_matching_prims(robot_prim_path):
        for link in robot.GetChildren():
            if not link.GetName().startswith("gsmini_gelpad"):
                continue
            for prim in Usd.PrimRange(link):
                if prim.IsA(UsdGeom.Mesh):
                    UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(visibility)
