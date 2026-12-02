from isaaclab.utils import configclass

"""Configuration for a tactile RGB simulation with Taxim."""


@configclass
class GelSightRandomizationCfg:
    """Parent class for the randomization ranges of a simulation approach.

    Subclasses declare one field per randomization, e.g. a ``(low, high)`` range of a parameter; ``None`` (default)
    leaves it as it is. Each env gets its own value, which is drawn anew when the env is reset
    (see :meth:`GelSightSimulator.randomize`).
    """


@configclass
class GelSightSimulatorCfg:
    """Parent Class for Simulation Approach Cfg classes.

    Basically, only `simulation_approach_class` is important (right now at least).
    It could very well be that this class is pretty much useless/overkill.
    """

    simulation_approach_class: type = None
    """"""
    device: str = "cuda"
    randomization: GelSightRandomizationCfg | None = None
    """Per-env randomization of simulation parameters. Only supported by approaches which declare randomizable
    parameters (:attr:`GelSightSimulator.RANDOMIZABLE`)."""
