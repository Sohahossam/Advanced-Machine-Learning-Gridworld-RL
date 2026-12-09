"""Unified policy loader for saved Coin Maze agents."""

from __future__ import annotations

import re
from pathlib import Path
import numpy as np

from q_learning.agent import QLearningAgent

from .base_agent import BaseAgent
from .policy_iteration import PolicyIterationAgent
from .reinforce import REINFORCEAgent
from .value_iteration import ValueIterationAgent

AGENT_REGISTRY: dict[str, type[BaseAgent]] = {
    "value_iteration": ValueIterationAgent,
    "policy_iteration": PolicyIterationAgent,
    "q_learning": QLearningAgent,
    "reinforce": REINFORCEAgent,
}


def load_policy(path: str | Path) -> BaseAgent:
    """Load any saved .npz agent policy by inspecting its stored algorithm tag."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Saved policy not found: {file_path}")

    with np.load(file_path, allow_pickle=False) as data:
        if "algorithm" not in data:
            raise ValueError(f"Missing 'algorithm' key in model archive: {file_path}")
        algorithm = str(data["algorithm"].item())

    if algorithm not in AGENT_REGISTRY:
        raise ValueError(f"Unsupported algorithm {algorithm!r} in {file_path}")

    return AGENT_REGISTRY[algorithm].load(file_path)


def discover_models(
    models_dir: str | Path = "models",
    algorithms: tuple[str, ...] = ("value_iteration", "q_learning", "reinforce"),
) -> dict[str, dict[int, Path]]:
    """Discover saved `seed_<N>.npz` files grouped by algorithm and seed."""
    root = Path(models_dir)
    discovered: dict[str, dict[int, Path]] = {}
    pattern = re.compile(r"^seed_(\d+)\.npz$")

    for algo in algorithms:
        algo_dir = root / algo
        if not algo_dir.exists():
            continue
        seed_map: dict[int, Path] = {}
        for item in sorted(algo_dir.glob("seed_*.npz")):
            match = pattern.match(item.name)
            if match:
                seed_map[int(match.group(1))] = item
        if seed_map:
            discovered[algo] = dict(sorted(seed_map.items()))
    return discovered
