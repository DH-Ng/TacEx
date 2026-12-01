"""Tests of the color mapping and the elastic quantities of the deformation visualization.

Pure numpy/torch tests, no Isaac Sim app needed:
    python -m pytest source/tacex_uipc/test/utils/test_deformation_values.py -v
"""

import importlib
import pathlib
import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

# load the modules without the `tacex_uipc` package, whose import pulls in Isaac Sim
_pkg = types.ModuleType("tacex_uipc_deform")
_pkg.__path__ = [str(pathlib.Path(__file__).resolve().parents[2] / "tacex_uipc" / "utils")]
sys.modules[_pkg.__name__] = _pkg
dv = importlib.import_module("tacex_uipc_deform.deformation_values")
ef = importlib.import_module("tacex_uipc_deform.elastic_field")


@pytest.mark.parametrize("name", list(dv.COLORMAPS))
def test_colormap_colors(name):
    stops = dv.COLORMAPS[name]
    colors = dv.colormap_colors(np.array([-1.0, 0.0, 1.0, 1.5]), name)
    np.testing.assert_allclose(colors, [stops[0], stops[0], stops[-1], stops[-1]])
    over = dv.colormap_colors(np.array([1.0, 1.5]), name, over_color=(1.0, 0.0, 1.0))
    np.testing.assert_allclose(over, [stops[-1], (1.0, 0.0, 1.0)])


def test_viridis_gets_brighter():
    colors = dv.colormap_colors(np.linspace(0, 1, 50), "viridis")
    assert np.all(np.diff(colors @ [0.2126, 0.7152, 0.0722]) > 0)


def test_unknown_colormap():
    with pytest.raises(ValueError):
        dv.colormap_colors(np.zeros(1), "rainbow")


def test_ramp_image_in_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    path = pathlib.Path(dv.create_ramp_image(colormap="turbo", width=64))
    assert path.is_relative_to(tmp_path)
    pixels = np.asarray(Image.open(path), dtype=float) / 255.0
    np.testing.assert_allclose(pixels[0, [0, -1]], np.array(dv.COLORMAPS["turbo"])[[0, -1]], atol=0.003)
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # no temporary files left
    modified = path.stat().st_mtime_ns
    assert dv.create_ramp_image(colormap="turbo", width=64) == str(path) and path.stat().st_mtime_ns == modified


def test_ramp_cache_falls_back_if_not_writable(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("XDG_CACHE_HOME", str(blocker))  # a file: no directory can be created in it
    assert dv.ramp_cache_dir().is_dir()


def test_normalize_over_range():
    values = torch.tensor([0.0, 1.0, 2.0, 10.0])
    assert dv.normalize_deform_values(values, (0.0, 2.0)).tolist() == [0.0, 0.5, 1.0, 1.0]
    assert dv.normalize_deform_values(values, (0.0, 2.0), clip_max=2.0).tolist() == [0.0, 0.5, 1.0, 2.0]


def test_elastic_field():
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    field = ef.StableNeoHookeanField(rest, tets, youngs_modulus=1e5, poisson_rate=0.4)
    assert field.compute(rest + 1.0).total_energy == pytest.approx(0.0, abs=1e-9)  # rigid motion
    deformed = rest.copy()
    deformed[4] += 0.2  # only the second tet deforms
    state = field.compute(deformed)
    assert state.tet_energy_density[0] == pytest.approx(0.0, abs=1e-9) and state.tet_energy_density[1] > 0
    assert state.energy_density[4] == pytest.approx(float(state.tet_energy_density[1]))
    assert state.energy_density[4] > state.energy_density[1] > 0  # shared vertices are averaged
    np.testing.assert_allclose(state.forces.sum(dim=0).numpy(), 0.0, atol=1e-8)
