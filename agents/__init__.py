"""Reinforcement learning and Dynamic Programming agents for Coin Maze."""

from .base_agent import BaseAgent
from .policy_iteration import PolicyIterationAgent, policy_evaluation, policy_iteration
from .policy_loader import AGENT_REGISTRY, discover_models, load_policy
from .reinforce import REINFORCEAgent, compute_discounted_returns, stable_softmax
from .value_iteration import ValueIterationAgent, value_iteration

__all__ = [
    "AGENT_REGISTRY",
    "BaseAgent",
    "PolicyIterationAgent",
    "REINFORCEAgent",
    "ValueIterationAgent",
    "compute_discounted_returns",
    "discover_models",
    "load_policy",
    "policy_evaluation",
    "policy_iteration",
    "stable_softmax",
    "value_iteration",
]
