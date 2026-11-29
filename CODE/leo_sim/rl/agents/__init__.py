"""Built-in RL agent plugins."""
from .ddqn import PerSatelliteTensorflowDDQN, TensorflowDDQN
from .qlearning import PerSatelliteTabularQLearning, TabularQLearning

__all__ = [
    "TensorflowDDQN", "PerSatelliteTensorflowDDQN",
    "TabularQLearning", "PerSatelliteTabularQLearning",
]

from . import primal_cvar as _primal_cvar
from . import pigou_online as _pigou_online

from .four_routing import (
    AETHERAgent, PAMSCDMDAgent, PAMSCPairAgent, IPAPMCMirrorAgent,
)

__all__ += [
    "PAMSCDMDAgent", "IPAPMCMirrorAgent", "PAMSCPairAgent", "AETHERAgent",
]
