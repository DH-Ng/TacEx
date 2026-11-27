"""Set up VS Code or VSCodium IntelliSense for the Python environment running this script.

Usage: <env>/bin/python .vscode/tools/setup_vscode_local.py [--pylance]

Use `--pylance` in Microsoft's VS Code; without it, the settings target basedpyright (e.g. for VSCodium).

Requires Isaac Sim installed via pip. Writes `pyrightconfig.json` and `.vscode/isaacsim_merged/`, and updates
`.vscode/settings.json` (previous version saved as `settings.backup.json`). Rerun after upgrading Isaac Sim
or adding an editable package. Note that `setup_vscode.py` overwrites `settings.json`.
"""
import argparse
import ast
import json
import re
import shutil
import sys
import sysconfig
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VSCODE = REPO / ".vscode"

parser = argparse.ArgumentParser(description="Set up IntelliSense for the Python environment running this script.")
parser.add_argument("--pylance", action="store_true", help="use Pylance instead of basedpyright")
args = parser.parse_args()

site = Path(sysconfig.get_paths()["purelib"])
paths = []
# editable installs that use import hooks (pyright cannot follow them)
for finder in sorted(site.glob("__editable___*_finder.py")):
    m = re.search(r"^MAPPING\b[^=]*= (\{.*\})$", finder.read_text(), re.MULTILINE)
    if m:
        paths += [str(Path(p).parent) for p in ast.literal_eval(m.group(1)).values()]
# Isaac Sim / Kit extensions
sim = site / "isaacsim"
if not (sim / "exts").is_dir():
    sys.exit(f"No pip-installed Isaac Sim found in {site}. Run this script with the python of your Isaac Lab env.")
for root in ("exts", "extscache", "extsPhysics", "kit/extscore", "kit/kernel/py"):
    base = sim / root
    if not base.is_dir():
        continue
    for ext in [base] if root == "kit/kernel/py" else sorted(base.iterdir()):
        if any((ext / n).is_dir() for n in ("omni", "isaacsim", "pxr", "carb", "usdrt")):
            paths.append(str(ext))
# `isaacsim` is split across many extensions, while site-packages/isaacsim has an __init__.py that
# pyright prefers over those namespace parts. Merge them into one tree of symlinks and search it first.
merged = VSCODE / "isaacsim_merged"
shutil.rmtree(merged, ignore_errors=True)  # does not follow symlinks


def merge(sources, target):
    if len(sources) == 1:
        target.symlink_to(sources[0])
        return
    target.mkdir(parents=True)
    children = {}
    for src in sources:
        for child in src.iterdir():
            if child.name != "__pycache__":
                children.setdefault(child.name, []).append(child)
    for name, found in children.items():
        dirs = [c for c in found if c.is_dir()]
        if dirs:
            merge(dirs, target / name)
        else:
            (target / name).symlink_to(found[0])


parts = [Path(p) / "isaacsim" for p in paths if Path(p).is_relative_to(sim)]
parts = [p for p in parts if p.is_dir()]
if parts:
    merge(parts, merged / "isaacsim")
    init = merged / "isaacsim" / "__init__.py"
    if not init.exists():
        init.symlink_to(sim / "__init__.py")
    paths.insert(0, str(merged))

config = {
    "extends": "./pyproject.toml",
    "venvPath": str(site.parents[3]),
    "venv": site.parents[2].name,
    "pythonVersion": sysconfig.get_python_version(),
    "extraPaths": list(dict.fromkeys(paths)),
}
(REPO / "pyrightconfig.json").write_text(json.dumps(config, indent=4) + "\n")
print(len(config["extraPaths"]), "extraPaths")

# editor settings (JSON with comments, so edit the text instead of re-serializing it)
settings = VSCODE / "settings.json"
old = settings.read_text() if settings.exists() else "{\n}\n"
# drop extraPaths: they are ignored when pyrightconfig.json exists
new = re.sub(r'(?m)^[ \t]*"python\.analysis\.extraPaths": \[(?s:.*?)\],?[ \t]*\n', "", old)
if args.pylance:
    server = {"python.languageServer": "Pylance"}
else:
    server = {
        "python.languageServer": "None",
        "basedpyright.analysis.diagnosticMode": "openFilesOnly",
        "basedpyright.analysis.indexing": True,
    }
for key, value in {"python.defaultInterpreterPath": sys.executable, **server}.items():
    entry = f'"{key}": {json.dumps(value)}'
    pattern = rf'(?m)^([ \t]*)"{re.escape(key)}"[ \t]*:[ \t]*(?:"[^"\n]*"|true|false)'
    new, count = re.subn(pattern, lambda m, entry=entry: m.group(1) + entry, new)
    if not count:
        new = new.replace("{\n", "{\n    " + entry + ",\n", 1)
if new != old:
    if settings.exists():
        (VSCODE / "settings.backup.json").write_text(old)
    settings.write_text(new)
print("Done. Reload the VSCodium window and select this interpreter:", sys.executable)
