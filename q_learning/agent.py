from __future__ import annotations

import json
import random
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any
import numpy as np


def _encode_key(key: Hashable) -> Any:
    if isinstance(key, tuple):
        return {"__type__": "tuple", "items": [_encode_key(k) for k in key]}
    if isinstance(key, bool):
        return {"__type__": "bool", "value": key}
    if isinstance(key, (int, np.integer)):
        return int(key)
    if isinstance(key, str):
        return key
    raise TypeError(f"Unsupported key type for JSON serialization: {type(key)!r}")


def _decode_key(raw: Any) -> Hashable:
    if isinstance(raw, dict):
        kind = raw.get("__type__")
        if kind == "tuple":
            return tuple(_decode_key(item) for item in raw["items"])
        if kind == "bool":
            return bool(raw["value"])
    return raw


class QLearningAgent:
    """Tabular Q-learning agent for discrete, hashable observations and actions."""

    algorithm_name = "q_learning"

    def __init__(
        self,
        actions: Sequence[Hashable] = (0, 1, 2, 3),
        *,
        learning_rate: float = 0.1,
        discount_factor: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.01,
        seed: int | None = None,
    ) -> None:
        if not actions:
            raise ValueError("actions must contain at least one action")
        if not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0.0 <= discount_factor <= 1.0:
            raise ValueError("discount_factor must be in [0, 1]")
        if not 0.0 <= min_epsilon <= epsilon <= 1.0:
            raise ValueError("epsilon and min_epsilon must satisfy 0 <= min_epsilon <= epsilon <= 1")
        if not 0.0 < epsilon_decay <= 1.0:
            raise ValueError("epsilon_decay must be in (0, 1]")

        self.actions = tuple(actions)
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must be unique")
        self.learning_rate = float(learning_rate)
        self.discount_factor = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.seed = seed
        self.q_table: dict[Hashable, dict[Hashable, float]] = {}
        self._random = random.Random(seed)
        self.training_time: float = 0.0
        self.metadata: dict[str, Any] = {}

    def q_value(self, state: Hashable, action: Hashable) -> float:
        self._validate_action(action)
        return self.q_table.get(state, {}).get(action, 0.0)

    def select_action(self, state: Hashable, *, explore: bool = True) -> Hashable:
        if explore and self._random.random() < self.epsilon:
            return self._random.choice(self.actions)

        values = [self.q_value(state, action) for action in self.actions]
        best_value = max(values)
        best_actions = [
            action for action, value in zip(self.actions, values) if value == best_value
        ]
        if not explore:
            return best_actions[0]
        return self._random.choice(best_actions)

    def action_probabilities(self, state: Hashable) -> np.ndarray:
        """Return greedy tie-broken action probabilities for the given state."""
        values = np.array([self.q_value(state, a) for a in self.actions], dtype=np.float64)
        best_val = np.max(values)
        mask = np.isclose(values, best_val, atol=1e-12)
        probs = mask.astype(np.float64)
        return probs / np.sum(probs)

    def state_value(self, state: Hashable) -> float:
        """Return max_a Q(state, a) (or 0.0 for unseen states)."""
        if state not in self.q_table:
            return 0.0
        return float(max(self.q_value(state, a) for a in self.actions))

    def get_policy_array(self, n_states: int = 1152) -> np.ndarray:
        """Extract deterministic greedy integer action per state index [0, n_states)."""
        policy = np.zeros(n_states, dtype=np.int64)
        for s in range(n_states):
            values = [self.q_value(s, a) for a in self.actions]
            policy[s] = int(np.argmax(values))
        return policy

    def get_value_array(self, n_states: int = 1152) -> np.ndarray:
        """Extract V(s) = max_a Q(s, a) for every state index [0, n_states)."""
        return np.array([self.state_value(s) for s in range(n_states)], dtype=np.float64)

    def update(
        self,
        state: Hashable,
        action: Hashable,
        reward: float,
        next_state: Hashable,
        *,
        terminated: bool,
    ) -> float:
        self._validate_action(action)
        current_value = self.q_value(state, action)
        next_value = 0.0
        if not terminated:
            next_value = max(self.q_value(next_state, candidate) for candidate in self.actions)

        target = reward + self.discount_factor * next_value
        updated_value = current_value + self.learning_rate * (target - current_value)
        self.q_table.setdefault(state, {})[action] = updated_value
        return updated_value

    def decay_exploration(self) -> None:
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def freeze(self) -> None:
        """Disable exploration for deterministic frozen evaluation."""
        self.epsilon = 0.0

    def save(self, path: str | Path, *, metadata: Mapping[str, Any] | None = None) -> None:
        """Save the Q-table, actions, and training metadata as a .npz archive."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        states = list(self.q_table.keys())
        q_matrix = np.zeros((len(states), len(self.actions)), dtype=np.float64)
        for row_idx, state in enumerate(states):
            for col_idx, action in enumerate(self.actions):
                q_matrix[row_idx, col_idx] = self.q_value(state, action)

        meta = dict(self.metadata)
        if metadata:
            meta.update(metadata)
        meta.setdefault("algorithm", self.algorithm_name)
        meta.setdefault("seed", self.seed)
        meta.setdefault("learning_rate", self.learning_rate)
        meta.setdefault("discount_factor", self.discount_factor)
        meta.setdefault("epsilon", self.epsilon)
        meta.setdefault("epsilon_decay", self.epsilon_decay)
        meta.setdefault("min_epsilon", self.min_epsilon)
        meta.setdefault("training_time", self.training_time)

        encoded_actions = [_encode_key(a) for a in self.actions]
        encoded_states = [_encode_key(s) for s in states]

        payload: dict[str, Any] = {
            "algorithm": np.array(self.algorithm_name),
            "actions_json": np.array(json.dumps(encoded_actions)),
            "states_json": np.array(json.dumps(encoded_states)),
            "q_matrix": q_matrix,
            "metadata_json": np.array(json.dumps(meta)),
        }
        if all(isinstance(a, (int, np.integer)) for a in self.actions) and list(self.actions) == list(range(len(self.actions))):
            # Store dense policy and Q-array for CoinMaze heatmaps/GUI when integer-indexed
            max_int_state = max((int(s) for s in states if isinstance(s, (int, np.integer))), default=-1)
            if max_int_state < 1152:
                payload["policy"] = self.get_policy_array(1152)
                payload["v_table"] = self.get_value_array(1152)

        np.savez(out_path, **payload)

    @classmethod
    def load(cls, path: str | Path) -> "QLearningAgent":
        """Load a saved QLearningAgent from a .npz archive."""
        with np.load(Path(path), allow_pickle=False) as data:
            meta = json.loads(str(data["metadata_json"].item()))
            actions = tuple(_decode_key(a) for a in json.loads(str(data["actions_json"].item())))
            states = [_decode_key(s) for s in json.loads(str(data["states_json"].item()))]
            q_matrix = data["q_matrix"].astype(np.float64)

            agent = cls(
                actions=actions,
                learning_rate=float(meta.get("learning_rate", 0.1)),
                discount_factor=float(meta.get("discount_factor", 0.99)),
                epsilon=float(meta.get("epsilon", 0.05)),
                epsilon_decay=float(meta.get("epsilon_decay", 0.995)),
                min_epsilon=float(meta.get("min_epsilon", 0.01)),
                seed=meta.get("seed"),
            )
            agent.training_time = float(meta.get("training_time", 0.0))
            agent.metadata = meta
            for row_idx, state in enumerate(states):
                agent.q_table[state] = {
                    action: float(q_matrix[row_idx, col_idx])
                    for col_idx, action in enumerate(actions)
                }
            return agent

    def _validate_action(self, action: Hashable) -> None:
        if action not in self.actions:
            raise ValueError(f"unknown action: {action!r}")
