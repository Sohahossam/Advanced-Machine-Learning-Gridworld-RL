"""Shared 6x6 Coin Maze reinforcement learning environment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping
import numpy as np

from .rewards import RewardConfig
from .state_encoder import (
    COIN_BIT,
    N,
    N_COINS,
    N_STATES,
    PHASES,
    decode,
    encode,
    state_to_features,
)
from .transition_model import (
    ACTION_NAMES,
    GOAL,
    N_ACTIONS,
    OBS_AT,
    START,
    WALLS,
    get_action_distribution,
    is_terminal,
    transition,
)


def load_env_config(config_path: str | Path) -> dict[str, Any]:
    """Load an environment JSON configuration file."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return json.load(f)


class CoinMazeEnv:
    """Shared 6x6 Coin Maze environment for DP, Q-learning, and REINFORCE.

    State space: 1,152 discrete Markov states encoding (row, col, phase, coin_mask).
    Action space: 4 discrete actions {0: UP, 1: DOWN, 2: LEFT, 3: RIGHT}.
    """

    def __init__(
        self,
        max_steps: int = 100,
        random_start: bool = False,
        seed: int | None = None,
        slip_prob: float = 0.0,
        reward_config: RewardConfig | Mapping[str, Any] | None = None,
        exclude_original_start: bool = False,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        if config is not None:
            max_steps = int(config.get("max_steps", max_steps))
            random_start = bool(config.get("random_start", random_start))
            slip_prob = float(config.get("slip_prob", slip_prob))
            exclude_original_start = bool(
                config.get("exclude_original_start", exclude_original_start)
            )
            if reward_config is None and "rewards" in config:
                reward_config = config["rewards"]

        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if not (0.0 <= slip_prob <= 1.0):
            raise ValueError("slip_prob must be in [0, 1]")

        if isinstance(reward_config, RewardConfig):
            self.reward_config = reward_config
        else:
            self.reward_config = RewardConfig.from_dict(reward_config)

        self.max_steps = max_steps
        self.random_start = random_start
        self.exclude_original_start = exclude_original_start
        self.slip_prob = slip_prob
        self.rng = np.random.default_rng(seed)

        self.n_states = N_STATES
        self.n_actions = N_ACTIONS
        self.actions = tuple(range(N_ACTIONS))
        self.state: tuple[int, int, int, int] | None = None
        self.steps = 0

    @classmethod
    def from_config(
        cls,
        config_or_path: str | Path | Mapping[str, Any],
        *,
        seed: int | None = None,
    ) -> "CoinMazeEnv":
        """Instantiate CoinMazeEnv from a JSON file path or configuration mapping."""
        if isinstance(config_or_path, (str, Path)):
            cfg = load_env_config(config_or_path)
        else:
            cfg = dict(config_or_path)
        return cls(config=cfg, seed=seed)

    def reset(self, seed: int | None = None) -> int:
        """Reset the environment and return the initial discrete state index."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.steps = 0
        if self.random_start:
            while True:
                r = int(self.rng.integers(N))
                c = int(self.rng.integers(N))
                phase = int(self.rng.integers(PHASES))
                st = (r, c, phase, 0)
                if self.exclude_original_start and st == (START[0], START[1], 0, 0):
                    continue
                if (r, c) not in WALLS and not is_terminal(st):
                    break
            self.state = st
        else:
            self.state = (START[0], START[1], 0, 0)
        return encode(*self.state)

    def step(self, action: int) -> tuple[int, float, bool, dict[str, Any]]:
        """Execute one step in the environment and return (next_state, reward, done, info)."""
        if self.state is None:
            raise RuntimeError("call reset() first")

        intended_action = int(action)
        if not (0 <= intended_action < N_ACTIONS):
            raise ValueError(f"Invalid action {action!r}; expected 0..{N_ACTIONS - 1}")

        executed_action = intended_action
        if self.slip_prob > 0.0:
            dist = get_action_distribution(intended_action, self.slip_prob)
            actions_list = [a for a, _ in dist]
            probs = [p for _, p in dist]
            executed_action = int(self.rng.choice(actions_list, p=probs))

        self.state, reward, terminated = transition(
            self.state,
            executed_action,
            reward_config=self.reward_config,
        )
        self.steps += 1
        r, c, phase, mask = self.state
        success = (r, c) == GOAL
        collision = (not success) and (r, c) in OBS_AT[phase]
        # Treat swap-collisions (where agent cell != obstacle cell) as collision too
        if terminated and not success:
            collision = True
        timeout = (not terminated) and self.steps >= self.max_steps
        info: dict[str, Any] = {
            "success": success,
            "collision": collision,
            "timeout": timeout,
            "terminated": terminated,
            "truncated": timeout,
            "coins": bin(mask).count("1"),
            "intended_action": intended_action,
            "executed_action": executed_action,
            "slipped": executed_action != intended_action,
        }
        return encode(*self.state), float(reward), bool(terminated or timeout), info

    def features(self, state_idx: int | None = None) -> np.ndarray:
        """Return normalized float32 feature vector for the current or given state."""
        st = decode(state_idx) if state_idx is not None else self.state
        if st is None:
            raise RuntimeError("call reset() first or provide state_idx")
        return state_to_features(st)

    def render(self, mode: str = "human") -> str | None:
        """Render the current grid as text."""
        if self.state is None:
            raise RuntimeError("call reset() first")
        r, c, phase, mask = self.state
        grid = [["." for _ in range(N)] for _ in range(N)]
        for wr, wc in WALLS:
            grid[wr][wc] = "#"
        for (cr, cc), bit in COIN_BIT.items():
            if not (mask >> bit) & 1:
                grid[cr][cc] = "$"
        grid[GOAL[0]][GOAL[1]] = "G"
        for orow, ocol in OBS_AT[phase]:
            grid[orow][ocol] = "X"
        grid[r][c] = "A"
        lines = [" ".join(row) for row in grid]
        lines.append(
            f"step {self.steps}  phase {phase}  coins {bin(mask).count('1')}/{N_COINS}"
        )
        output = "\n".join(lines) + "\n"
        if mode == "ansi":
            return output
        print(output)
        return None
