This branch targets **Isaac Lab 3.0** (Isaac Sim 6.2, Python 3.12) and uses [uv](https://docs.astral.sh/uv/) for the setup.
TacEx is a uv project that sits next to an Isaac Lab 3.0 checkout, so `uv run` handles the environment for you.

# Installing TacEx [Core]

**0.** Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and the build tools, then clone Isaac Lab 3.0 and TacEx next to each other:

```bash
sudo apt install cmake build-essential
git clone https://github.com/isaac-sim/IsaacLab IsaacLab-3.0
git -C IsaacLab-3.0 checkout <Isaac Lab 3.0 branch/tag>
git clone --recurse-submodules https://github.com/DH-Ng/TacEx.git
cd TacEx
```

> TacEx expects Isaac Lab at `../IsaacLab-3.0`. If it lives elsewhere, change the `isaaclab-dev` path in `[tool.uv.sources]` of `pyproject.toml`.

**1.** Create the environment (Isaac Lab, Isaac Sim and the core TacEx packages `tacex`, `tacex_assets`, `tacex_tasks`):
```bash
uv sync --extra isaacsim
```
This is optional, because `uv run --extra isaacsim ...` syncs automatically. The environment is created in `TacEx/.venv`.

**2.** Verify that TacEx works by running an example:

```bash
uv run --extra isaacsim python scripts/demos/tactile_sim_approaches/run_taxim_sim.py --viz kit
```

And here is an RL example:
```bash
uv run --extra isaacsim python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task TacEx-Reach-Franka-Direct-v0 --num_envs 2048 --viz none
```

> The first start of Kit in a new environment takes a few minutes (RTX shader compilation).
> `tacex_uipc` is not ported to Isaac Lab 3.0 yet, so it is not part of this install.
> The `[tool.uv]` settings in `pyproject.toml` mirror Isaac Lab's. Update them when you switch Isaac Lab versions.

# Installing TacEx [UIPC]
The `tacex_uipc` package is responsible for the [UIPC](https://spirimirror.github.io/libuipc-doc/) simulation in TacEx.

**0.** Install the [libuipc dependencies](https://spirimirror.github.io/libuipc-doc/build_install/linux/):
* If not installed yet, install Vcpkg

```bash
mkdir ~/Toolchain
cd ~/Toolchain
git clone https://github.com/microsoft/vcpkg.git
cd vcpkg
./bootstrap-vcpkg.sh -disableMetrics
```

* Set the System Environment Variable  `CMAKE_TOOLCHAIN_FILE` to let CMake detect Vcpkg. If you installed it like above, you can do this:

```bash
# Write in ~/.bashrc
export CMAKE_TOOLCHAIN_FILE="$HOME/Toolchain/vcpkg/scripts/buildsystems/vcpkg.cmake"
```

* We also need `CMake >= 3.26`, `GCC >= 11.4` and `Cuda >= 12.4` to build libuipc. Install this into the Isaac Sim python env:

```bash
# Inside the root dir of TacEx repo
conda activate env_isaaclab
conda env update -n env_isaaclab --file ./source/tacex_uipc/libuipc/conda/env.yaml
```
<!-- > If Cuda 12.4 does not work for, try updating your Nvidia drivers or try to use an older Cuda version by adjusting the env.yaml file (e.g. Cuda 12.2). -->

**1.** Install `tacex_uipc`
```bash
# This also builds `libuipc` and pip installs the python bindings.
conda activate env_isaaclab
pip install -e source/tacex_uipc -v
```
> You can also install all TacEx packages with `./tacex.sh -i all`.

**2.** Verify that the `tacex_uipc` works by running an example:

```bash
python ./scripts/benchmarking/tactile_sim_performance/run_ball_rolling_experiment.py --num_envs 1 --debug_vis --env uipc
```

# Code formatting

There is a pre-commit template to automatically format your code.
To install pre-commit:

```bash
pip install pre-commit
```

Then you can run pre-commit with:

```bash
pre-commit run --all-files
```

# Setup Vscode

Full setup Guide can be found [here](https://isaac-sim.github.io/IsaacLab/main/source/overview/developer-guide/vs_code.html#setting-up-visual-studio-code).

In a nutshell:

1. Run VSCode Tasks, by pressing `Ctrl+Shift+P`and selecting `Tasks: Run Task`
2. Select `setup_python_env` in the drop down menu.

Now you should have

- `.vscode/launch.json`, which contains the launch configurations for debugging python code.
- `.vscode/settings.json`, which contains the settings for the python interpreter and the python environment.
