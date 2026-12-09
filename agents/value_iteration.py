"""Value Iteration agent for the 6x6 Coin Maze MDP."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
import numpy as np

from environment.rewards import RewardConfig
from environment.state_encoder import N_STATES
from environment.transition_model import N_ACTIONS, build_model

from .base_agent import BaseAgent


def value_iteration(
    gamma: float = 0.99,
    theta: float = 1e-6,
    max_iters: int = 10_000,
    reward_config: RewardConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run Value Iteration on the Coin Maze MDP and return (V, policy, info)."""
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    if theta <= 0.0:
        raise ValueError(f"theta must be positive, got {theta}")
    if max_iters <= 0:
        raise ValueError(f"max_iters must be positive, got {max_iters}")

    start_time = time.perf_counter()
    nxt, rew, done = build_model(reward_config=reward_config)
    v_table = np.zeros(N_STATES, dtype=np.float64)
    deltas: list[float] = []

    for _ in range(max_iters):
        q_table = rew + gamma * (~done) * v_table[nxt]
        v_new = q_table.max(axis=1)
        delta = float(np.abs(v_new - v_table).max())
        deltas.append(delta)
        v_table = v_new
        if delta < theta:
            break

    elapsed = time.perf_counter() - start_time
    q_table = rew + gamma * (~done) * v_table[nxt]
    policy = q_table.argmax(axis=1).astype(np.int64)
    info: dict[str, Any] = {
        "deltas": deltas,
        "iters": len(deltas),
        "time": elapsed,
        "q_table": q_table,
    }
    return v_table, policy, info


class ValueIterationAgent(BaseAgent):
    """Exact Dynamic Programming agent solved via Bellman optimality updates."""

    algorithm_name = "value_iteration"

    def __init__(
        self,
        *,
        gamma: float = 0.99,
        tolerance: float = 1e-6,
        max_iterations: int = 10_000,
        seed: int | None = None,
        reward_config: RewardConfig | None = None,
    ) -> None:
        self.gamma = float(gamma)
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self.seed = seed
        self.reward_config = reward_config
        self.rng = np.random.default_rng(seed)

        self.v_table = np.zeros(N_STATES, dtype=np.float64)
        self.q_table = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
        self.policy = np.zeros(N_STATES, dtype=np.int64)
        self.deltas: list[float] = []
        self.iterations: int = 0
        self.training_time: float = 0.0
        self.metadata: dict[str, Any] = {}

    def train(self, reward_config: RewardConfig | None = None) -> dict[str, Any]:
        """Solve the MDP via Value Iteration and return planning diagnostics."""
        cfg = reward_config if reward_config is not None else self.reward_config
        v_table, policy, info = value_iteration(
            gamma=self.gamma,
            theta=self.tolerance,
            max_iters=self.max_iterations,
            reward_config=cfg,
        )
        self.v_table = v_table
        self.q_table = info["q_table"]
        self.policy = policy
        self.deltas = list(info["deltas"])
        self.iterations = int(info["iters"])
        self.training_time = float(info["time"])
        self.metadata = {
            "algorithm": self.algorithm_name,
            "seed": self.seed,
            "gamma": self.gamma,
            "tolerance": self.tolerance,
            "max_iterations": self.max_iterations,
            "iterations": self.iterations,
            "training_time": self.training_time,
            "final_delta": self.deltas[-1] if self.deltas else 0.0,
        }
        return self.metadata

    def select_action(self, state: int, *, explore: bool = False) -> int:
        if explore and self.rng.random() < 0.05:
            return int(self.rng.integers(N_ACTIONS))
        return int(self.policy[int(state)])

    def action_probabilities(self, state: int) -> np.ndarray:
        probs = np.zeros(N_ACTIONS, dtype=np.float64)
        probs[int(self.policy[int(state)])] = 1.0
        return probs

    def state_value(self, state: int) -> float:
        return float(self.v_table[int(state)])

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_path,
            algorithm=np.array(self.algorithm_name),
            policy=self.policy.astype(np.int64),
            v_table=self.v_table.astype(np.float64),
            q_table=self.q_table.astype(np.float64),
            deltas=np.array(self.deltas, dtype=np.float64),
            metadata_json=np.array(json.dumps(self.metadata)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ValueIterationAgent":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"].item()))
            agent = cls(
                gamma=float(meta.get("gamma", 0.99)),
                tolerance=float(meta.get("tolerance", 1e-6)),
                max_iterations=int(meta.get("max_iterations", 10_000)),
                seed=meta.get("seed"),
            )
            agent.policy = data["policy"].astype(np.int64)
            agent.v_table = data["v_table"].astype(np.float64)
            agent.q_table = data["q_table"].astype(np.float64)
            agent.deltas = data["deltas"].astype(np.float64).tolist()
            agent.iterations = int(meta.get("iterations", len(agent.deltas)))
            agent.training_time = float(meta.get("training_time", 0.0))
            agent.metadata = meta
            return agent
