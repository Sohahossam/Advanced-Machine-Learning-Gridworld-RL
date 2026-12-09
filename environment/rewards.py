"""Centralized reward configuration and calculation for Coin Maze."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

STEP_PENALTY: float = -1.0
WALL_PENALTY: float = -2.0
COIN_REWARD: float = 10.0
GOAL_REWARD: float = 50.0
COLLISION_PENALTY: float = -50.0


@dataclass(frozen=True)
class RewardConfig:
    """Reward parameters for the Coin Maze environment."""

    step_penalty: float = STEP_PENALTY
    wall_penalty: float = WALL_PENALTY
    coin_reward: float = COIN_REWARD
    goal_reward: float = GOAL_REWARD
    collision_penalty: float = COLLISION_PENALTY

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "RewardConfig":
        if not data:
            return cls()
        return cls(
            step_penalty=float(data.get("step_penalty", STEP_PENALTY)),
            wall_penalty=float(data.get("wall_penalty", WALL_PENALTY)),
            coin_reward=float(data.get("coin_reward", COIN_REWARD)),
            goal_reward=float(data.get("goal_reward", GOAL_REWARD)),
            collision_penalty=float(data.get("collision_penalty", COLLISION_PENALTY)),
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def compute_reward(
    *,
    hit_wall: bool = False,
    hit_obstacle: bool = False,
    collected_coin: bool = False,
    reached_goal: bool = False,
    config: RewardConfig | None = None,
) -> float:
    """Compute step reward matching the original Coin Maze specification."""
    cfg = config or RewardConfig()
    if hit_obstacle:
        return cfg.collision_penalty

    reward = cfg.step_penalty
    if hit_wall:
        reward += cfg.wall_penalty
    if collected_coin:
        reward += cfg.coin_reward
    if reached_goal:
        reward += cfg.goal_reward
    return reward
