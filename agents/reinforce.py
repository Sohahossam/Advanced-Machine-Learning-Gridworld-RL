"""REINFORCE (Monte Carlo Policy Gradient) agent implemented from scratch in NumPy."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
import numpy as np

from environment.state_encoder import N_STATES
from environment.transition_model import N_ACTIONS

from .base_agent import BaseAgent


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities over a 1D vector."""
    shifted = logits - np.max(logits)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals)


def compute_discounted_returns(rewards: list[float], gamma: float) -> np.ndarray:
    """Compute discounted Monte Carlo returns G_t for each step t in an episode."""
    returns = np.zeros(len(rewards), dtype=np.float64)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


class REINFORCEAgent(BaseAgent):
    """Tabular softmax REINFORCE agent with optional state-value baseline and entropy bonus."""

    algorithm_name = "reinforce"

    def __init__(
        self,
        *,
        n_states: int = N_STATES,
        n_actions: int = N_ACTIONS,
        learning_rate: float = 0.001,
        gamma: float = 0.99,
        use_baseline: bool = True,
        baseline_lr: float = 0.1,
        entropy_coef: float = 0.01,
        seed: int | None = None,
    ) -> None:
        if learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")

        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.use_baseline = bool(use_baseline)
        self.baseline_lr = float(baseline_lr)
        self.entropy_coef = float(entropy_coef)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.theta = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.baseline = np.zeros(self.n_states, dtype=np.float64)
        self.training_time: float = 0.0
        self.metadata: dict[str, Any] = {}

    def action_probabilities(self, state: int) -> np.ndarray:
        """Return softmax action probabilities pi(a | state)."""
        return stable_softmax(self.theta[int(state)])

    def select_action(self, state: int, *, explore: bool = False) -> int:
        """Sample from softmax policy when exploring, or choose greedy argmax when frozen."""
        probs = self.action_probabilities(int(state))
        if explore:
            return int(self.rng.choice(self.n_actions, p=probs))
        return int(np.argmax(probs))

    def state_value(self, state: int) -> float:
        """Return learned baseline value V(state)."""
        return float(self.baseline[int(state)])

    def update_episode(
        self,
        states: list[int],
        actions: list[int],
        rewards: list[float],
    ) -> float:
        """Perform a Monte Carlo policy-gradient update from one completed trajectory."""
        if not states:
            return 0.0
        returns = compute_discounted_returns(rewards, self.gamma)
        total_loss_proxy = 0.0

        for state, action, g_t in zip(states, actions, returns):
            s = int(state)
            a = int(action)
            probs = self.action_probabilities(s)
            if self.use_baseline:
                advantage = g_t - self.baseline[s]
                self.baseline[s] += self.baseline_lr * advantage
            else:
                advantage = g_t

            # Policy gradient of log pi(a|s): e_a - pi(.|s)
            grad_log = -probs
            grad_log[a] += 1.0

            # Optional entropy regularization gradient: d/dtheta H(pi) = -sum_b pi_b (log pi_b + H)
            if self.entropy_coef > 0.0:
                log_probs = np.log(np.clip(probs, 1e-12, 1.0))
                entropy = -np.sum(probs * log_probs)
                grad_entropy = -probs * (log_probs + entropy)
                step = advantage * grad_log + self.entropy_coef * grad_entropy
            else:
                step = advantage * grad_log

            self.theta[s] += self.learning_rate * step
            total_loss_proxy += float(-advantage * np.log(max(probs[a], 1e-12)))

        return total_loss_proxy

    def train(
        self,
        env_factory: Callable[[], Any],
        *,
        episodes: int = 20_000,
        max_steps: int = 100,
    ) -> list[dict[str, Any]]:
        """Train the REINFORCE agent for `episodes` trajectories and return per-episode history."""
        if episodes <= 0:
            raise ValueError("episodes must be positive")
        env = env_factory()
        history: list[dict[str, Any]] = []
        start_time = time.perf_counter()

        for ep in range(1, episodes + 1):
            reset_seed = (self.seed + ep - 1) if (ep == 1 and self.seed is not None) else None
            state = env.reset(seed=reset_seed) if reset_seed is not None else env.reset()
            states: list[int] = []
            actions: list[int] = []
            rewards: list[float] = []
            info: dict[str, Any] = {}

            for _ in range(max_steps):
                action = self.select_action(int(state), explore=True)
                next_state, reward, done, info = env.step(action)
                states.append(int(state))
                actions.append(int(action))
                rewards.append(float(reward))
                state = next_state
                if done:
                    break

            self.update_episode(states, actions, rewards)
            history.append(
                {
                    "episode": ep,
                    "reward": float(sum(rewards)),
                    "steps": len(rewards),
                    "success": bool(info.get("success", False)),
                    "collision": bool(info.get("collision", False)),
                    "timeout": bool(info.get("timeout", False)),
                    "coins": int(info.get("coins", 0)),
                }
            )

        self.training_time = time.perf_counter() - start_time
        self.metadata = {
            "algorithm": self.algorithm_name,
            "seed": self.seed,
            "learning_rate": self.learning_rate,
            "gamma": self.gamma,
            "use_baseline": self.use_baseline,
            "baseline_lr": self.baseline_lr,
            "entropy_coef": self.entropy_coef,
            "episodes": episodes,
            "max_steps": max_steps,
            "training_time": self.training_time,
        }
        return history

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        policy = self.get_policy_array(self.n_states)
        np.savez(
            out_path,
            algorithm=np.array(self.algorithm_name),
            theta=self.theta.astype(np.float64),
            baseline=self.baseline.astype(np.float64),
            policy=policy.astype(np.int64),
            metadata_json=np.array(json.dumps(self.metadata)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "REINFORCEAgent":
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"].item()))
            theta = data["theta"].astype(np.float64)
            baseline = data["baseline"].astype(np.float64)
            agent = cls(
                n_states=theta.shape[0],
                n_actions=theta.shape[1],
                learning_rate=float(meta.get("learning_rate", 0.001)),
                gamma=float(meta.get("gamma", 0.99)),
                use_baseline=bool(meta.get("use_baseline", True)),
                baseline_lr=float(meta.get("baseline_lr", 0.1)),
                entropy_coef=float(meta.get("entropy_coef", 0.01)),
                seed=meta.get("seed"),
            )
            agent.theta = theta
            agent.baseline = baseline
            agent.training_time = float(meta.get("training_time", 0.0))
            agent.metadata = meta
            return agent
