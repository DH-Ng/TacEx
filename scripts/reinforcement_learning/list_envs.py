"""
Script to print all the available environments in the extension.

The script iterates over all registered environments and stores the details in a table.
It prints the name of the environment, the entry point and the config file.

Run
    uv run python scripts/reinforcement_learning/list_envs.py
"""

"""Launch Isaac Sim Simulator first."""

import contextlib

from isaaclab.app import launch_simulation

# launch omniverse app
simulation = contextlib.ExitStack()
simulation.enter_context(launch_simulation(None, {"headless": True}))


"""Rest everything follows."""

import gymnasium as gym
from prettytable import PrettyTable

# Import extensions to set up environment tasks
import tacex_tasks  # noqa: F401

TEMPLATE = "TacEx"


def main():
    """Print all TacEx environments registered in `tacex_tasks` extension."""
    # print all the available environments
    table = PrettyTable(["S. No.", "Task Name", "Entry Point", "Config"])
    table.title = "Available Environments in TacEx"
    # set alignment of table columns
    table.align["Task Name"] = "l"
    table.align["Entry Point"] = "l"
    table.align["Config"] = "l"

    # count of environments
    index = 0
    # acquire all Isaac environments names
    for task_spec in gym.registry.values():
        if f"{TEMPLATE}-" in task_spec.id:
            # add details to table
            table.add_row([index + 1, task_spec.id, task_spec.entry_point, task_spec.kwargs["env_cfg_entry_point"]])
            # increment count
            index += 1

    print(table)


if __name__ == "__main__":
    try:
        # run the main function
        main()
    except Exception as e:
        raise e
    finally:
        # close the app
        simulation.close()
