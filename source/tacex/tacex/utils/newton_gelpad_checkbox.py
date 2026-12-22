"""A "Show Gelpads" checkbox for the Newton viewers (``--viz newton_gl``).

The Newton viewer does not follow the USD visibility: it draws what the Newton model contained when it was built. The
checkbox changes the model and the draw batches of the viewer instead. :class:`~tacex.articulation.TacExRobot` adds it
automatically, see :attr:`~tacex.articulation.TacExRobotCfg.newton_gelpad_checkbox`.
"""

from __future__ import annotations


def add_newton_gelpad_checkbox(visualizers, visible: bool = False) -> None:
    """Adds a "Show Gelpads" checkbox to the panel of the Newton viewers.

    Does nothing for other visualizers and for viewers which already have the checkbox.

    Args:
        visualizers: The visualizers of the running simulation, i.e. ``env.sim.visualizers``.
        visible: Initial state of the checkbox.
    """
    for visualizer in visualizers:
        # Isaac Lab has no public access to the viewer of a visualizer
        viewer = getattr(visualizer, "_viewer", None)
        if not hasattr(viewer, "_shape_to_batch") or not hasattr(visualizer, "register_ui_callback"):
            continue
        if getattr(viewer, "_has_gelpad_checkbox", False):  # e.g. several robots
            continue
        viewer._has_gelpad_checkbox = True

        def draw(imgui, viewer=viewer, state=[visible]):
            changed, state[0] = imgui.checkbox("Show Gelpads", state[0])
            if changed:
                set_newton_gelpad_visibility(viewer, state[0])

        set_newton_gelpad_visibility(viewer, visible)
        visualizer.register_ui_callback(draw, position="rendering")


def set_newton_gelpad_visibility(viewer, visible: bool) -> None:
    """Shows or hides the gelpads in a running Newton viewer. Only drawing is affected, not the simulation.

    Covers rigid gelpads and soft (deformable) ones. The viewer draws all deformables with one switch, so other
    deformables of the scene are hidden together with soft gelpads. Rigid gelpad meshes without collisions, which soft
    gelpads replace, always stay hidden then.

    The viewer reads the shape flags only when it is set up, so they are also changed in its draw batches.

    Args:
        viewer: A Newton viewer with a model.
        visible: Whether the gelpads are drawn.
    """
    import newton

    model = viewer.model
    flags = model.shape_flags.numpy().copy()
    colors = model.shape_color.numpy().copy()
    bit = int(newton.ShapeFlags.VISIBLE)
    soft = model.tri_count > 0
    if soft:
        viewer.show_triangles = visible
    found = False
    for i, label in enumerate(model.shape_label):
        if "/gsmini_gelpad" not in label and "/gelsight_mini_gelpad" not in label:
            continue
        found = True
        replaced = soft and not flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)
        show = visible and not replaced
        flags[i] = flags[i] | bit if show else flags[i] & ~bit
        colors[i] = (0.12, 0.12, 0.12)
        if (batch := viewer._shape_to_batch[i]) is not None:
            batch.flags = batch.flags | bit if show else batch.flags & ~bit
    if found:
        model.shape_flags.assign(flags)
        model.shape_color.assign(colors)
        viewer.model_changed = True
