"""Standard interface for all Coin Maze RL agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
import numpy as np


class BaseAgent(ABC):
    """Common interface shared by Value Iteration, Policy Iteration, Q-learning, and REINFORCE."""

    algorithm_name: str = "base"

    @abstractmethod
    def select_action(self, state: int, *, explore: bool = False) -> int:
        """Select an integer action in {0, 1, 2, 3} for the given discrete state."""

    @abstractmethod
    def action_probabilities(self, state: int) -> np.ndarray:
        """Return a probability distribution of shape (n_actions,) for the given state."""

    @abstractmethod
    def state_value(self, state: int) -> float:
        """Return the estimated value V(state) for visualization and diagnostics."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist the trained/planned agent policy and parameters to disk (.npz)."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "BaseAgent":
        """Load a saved agent policy from disk (.npz)."""

    def get_policy_array(self, n_states: int) -> np.ndarray:
        """Extract the greedy action index for every state in [0, n_states)."""
        return np.array(
            [int(self.select_action(s, explore=False)) for s in range(n_states)],
            dtype=np.int64,
        )

    def get_value_array(self, n_states: int) -> np.ndarray:
        """Extract V(s) for every state in [0, n_states)."""
        return np.array(
            [float(self.state_value(s)) for s in range(n_states)],
            dtype=np.float64,
        )

    def get_metadata(self) -> dict[str, Any]:
        """Return training/planning metadata associated with this agent."""
        return dict(getattr(self, "metadata", {}))
