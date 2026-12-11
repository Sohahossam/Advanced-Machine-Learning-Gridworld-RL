from __future__ import annotations

import random
from collections.abc import Hashable, Sequence


class QLearningAgent:
    """Tabular Q-learning agent for discrete, hashable observations and actions."""

    def __init__(
        self,
        actions: Sequence[Hashable],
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
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.q_table: dict[Hashable, dict[Hashable, float]] = {}
        self._random = random.Random(seed)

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
        return self._random.choice(best_actions)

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

    def _validate_action(self, action: Hashable) -> None:
        if action not in self.actions:
            raise ValueError(f"unknown action: {action!r}")
