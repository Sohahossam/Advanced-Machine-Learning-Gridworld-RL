"""Policy Iteration agent for the 6x6 Coin Maze MDP (additional DP baseline)."""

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


def policy_evaluation(
    policy: np.ndarray,
    nxt: np.ndarray,
    rew: np.ndarray,
    done: np.ndarray,
    gamma: float,
    theta: float = 1e-6,
    max_eval_iters: int = 10_000,
) -> np.ndarray:
    """Iterative policy evaluation for a deterministic policy."""
    v_table = np.zeros(N_STATES, dtype=np.float64)
    idx = np.arange(N_STATES)
    for _ in range(max_eval_iters):
        v_new = rew[idx, policy] + gamma * (~done[idx, policy]) * v_table[nxt[idx, policy]]
        if float(np.abs(v_new - v_table).max()) < theta:
            return v_new
        v_table = v_new
    return v_table


def policy_iteration(
    gamma: float = 0.99,
    theta: float = 1e-6,
    max_iters: int = 1000,
    reward_config: RewardConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run Policy Iteration on the Coin Maze MDP and return (V, policy, info)."""
    nxt, rew, done = build_model(reward_config=reward_config)
    policy = np.zeros(N_STATES, dtype=np.int64)
    start_time = time.perf_counter()
    iters = 0
    v_table = np.zeros(N_STATES, dtype=np.float64)
    q_table = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)

    for _ in range(max_iters):
        iters += 1
        v_table = policy_evaluation(policy, nxt, rew, done, gamma, theta=theta)
        q_table = rew + gamma * (~done) * v_table[nxt]
        new_policy = q_table.argmax(axis=1).astype(np.int64)
        if np.array_equal(new_policy, policy):
            break
        policy = new_policy

    elapsed = time.perf_counter() - start_time
    return v_table, policy, {"iters": iters, "time": elapsed, "q_table": q_table}


class PolicyIterationAgent(BaseAgent):
    """Exact Dynamic Programming agent solved via Policy Iteration."""

    algorithm_name = "policy_iteration"

    def __init__(
        self,
        *,
        gamma: float = 0.99,
        tolerance: float = 1e-6,
        max_iterations: int = 1000,
        seed: int | None = None,
        reward_config: RewardConfig | None = None,
    ) -> None:
        self.gamma = float(gamma)
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)
        self.seed = seed
        self.reward_config = reward_config

        self.v_table = np.zeros(N_STATES, dtype=np.float64)
        self.q_table = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
        self.policy = np.zeros(N_STATES, dtype=np.int64)
        self.iterations: int = 0
        self.training_time: float = 0.0
        self.metadata: dict[str, Any] = {}

    def train(self, reward_config: RewardConfig | None = None) -> dict[str, Any]:
        cfg = reward_config if reward_config is not None else self.reward_config
        v_table, policy, info = policy_iteration(
            gamma=self.gamma,
            theta=self.tolerance,
            max_iters=self.max_iterations,
            reward_config=cfg,
        )
        self.v_table = v_table
        self.q_table = info["q_table"]
        self.policy = policy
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
        }
        return self.metadata

    def select_action(self, state: int, *, explore: bool = False) -> int:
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
            metadata_json=np.array(json.dumps(self.metadata)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "PolicyIterationAgent":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"].item()))
            agent = cls(
                gamma=float(meta.get("gamma", 0.99)),
                tolerance=float(meta.get("tolerance", 1e-6)),
                max_iterations=int(meta.get("max_iterations", 1000)),
                seed=meta.get("seed"),
            )
            agent.policy = data["policy"].astype(np.int64)
            agent.v_table = data["v_table"].astype(np.float64)
            agent.q_table = data["q_table"].astype(np.float64)
            agent.iterations = int(meta.get("iterations", 0))
            agent.training_time = float(meta.get("training_time", 0.0))
            agent.metadata = meta
            return agent
