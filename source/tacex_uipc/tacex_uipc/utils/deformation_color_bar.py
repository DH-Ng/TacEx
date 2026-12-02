"""Color bar (legend) of the deformation visualization. Needs ``omni.ui``, i.e. an app with GUI extensions."""

from __future__ import annotations

import omni.ui as ui

from .deformation_values import DEFAULT_COLORMAP, OVER_RANGE_COLOR, create_ramp_image


def _abgr(color) -> int:
    r, g, b = (int(255 * c) for c in color[:3])
    return 0xFF000000 | b << 16 | g << 8 | r


class DeformationColorBar:
    """Gradient of a color map with the values of its range, built into the current ``omni.ui`` layout."""

    def __init__(self, colormap: str = DEFAULT_COLORMAP, over_color=OVER_RANGE_COLOR):
        self._colormap = None
        with ui.VStack(height=0, spacing=2):
            self._title = ui.Label("", word_wrap=True)
            self._image = ui.Image(height=18, fill_policy=ui.FillPolicy.STRETCH)
            with ui.HStack(height=0):
                self._labels = [
                    ui.Label("", alignment=alignment)
                    for alignment in (ui.Alignment.LEFT, ui.Alignment.CENTER, ui.Alignment.RIGHT)
                ]
            self._over = ui.HStack(height=14, spacing=5)
            with self._over:
                self._over_swatch = ui.Rectangle(width=14)
                ui.Label("above the range")
        self.set_colormap(colormap)
        self._set_over_color(over_color)

    def set_colormap(self, colormap: str):
        if colormap == self._colormap:
            return  # don't reload the image, e.g. in every frame
        self._colormap = colormap
        self._image.source_url = create_ramp_image(colormap=colormap)

    def _set_over_color(self, color):
        self._over.visible = color is not None
        if color is not None:
            self._over_swatch.style = {"background_color": _abgr(color)}

    def update(self, title: str, upper: float, lower: float = 0.0, log_scale: bool = False, log_decades: float = 3.0):
        """Sets the title and the values at the start, middle and end of the color bar."""
        if log_scale:
            lower = max(lower, upper * 10.0 ** (-log_decades))
            middle = (max(lower, 1e-300) * upper) ** 0.5
            title += " (log scale)"
        else:
            middle = 0.5 * (lower + upper)
        self._title.text = title
        for label, value in zip(self._labels, (lower, middle, upper)):
            label.text = f"{value:.4g}"

    def clear(self, text: str):
        """Shows only a text, without values."""
        self._title.text = text
        for label in self._labels:
            label.text = ""


class DeformationColorBarWindow:
    """A window with a :class:`DeformationColorBar`."""

    def __init__(self, title: str, colormap: str = DEFAULT_COLORMAP, over_color=OVER_RANGE_COLOR):
        self.window = ui.Window(title, width=320, height=130)
        with self.window.frame:
            self.bar = DeformationColorBar(colormap, over_color)

    def destroy(self):
        self.window.destroy()
