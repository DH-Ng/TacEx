"""Unit tests for the isolation of native console output / working directory files (``utils/native_output.py``).

Pure python test, no Isaac Sim app needed:
    python -m pytest source/tacex_uipc/test/meshing/test_native_output.py -v
"""

import ctypes
import importlib.util
import os
import pathlib

import pytest

# load the module directly: importing the `tacex_uipc` package pulls in Isaac Sim
_spec = importlib.util.spec_from_file_location(
    "native_output",
    pathlib.Path(__file__).resolve().parents[2] / "tacex_uipc" / "utils" / "native_output.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
isolate_native_output = _mod.isolate_native_output

_LIBC = ctypes.CDLL(None)


def _native_print(text: str):
    """Writes via C stdio (like C++ std::cout), bypassing Python's sys.stdout."""
    _LIBC.puts(text.encode())
    _LIBC.fflush(None)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    d = tmp_path / "cwd"
    d.mkdir()
    monkeypatch.chdir(d)
    return d


def test_native_output_and_files_isolated(workdir, capfd):
    with isolate_native_output("probe") as tmp_dir:
        _native_print("native stdout")
        os.write(2, b"native stderr\n")
        pathlib.Path("__tracked_surface.stl").write_text("debug")
        assert os.getcwd() == tmp_dir
    out, err = capfd.readouterr()
    # (Python prints are not checked: pytest replaces sys.stdout, so they bypass fd 1 only under pytest)
    assert "native" not in out + err
    assert os.getcwd() == str(workdir)
    assert list(workdir.iterdir()) == []  # nothing written into the real working directory
    assert not os.path.exists(tmp_dir)  # temporary directory removed
    # console works again afterwards
    _native_print("after")
    assert "after" in capfd.readouterr().out


def test_log_kept_in_log_dir(workdir, tmp_path):
    log_dir = tmp_path / "logs"
    with isolate_native_output("probe", log_dir=str(log_dir)):
        _native_print("keep me")
    logs = list(log_dir.glob("probe_*.log"))
    assert len(logs) == 1 and "keep me" in logs[0].read_text()


def test_restored_on_error(workdir, capfd):
    with pytest.raises(RuntimeError):
        with isolate_native_output("probe"):
            _native_print("line before failure")
            raise RuntimeError("boom")
    assert os.getcwd() == str(workdir)
    _, err = capfd.readouterr()
    assert "line before failure" in err  # log tail shown for debugging
