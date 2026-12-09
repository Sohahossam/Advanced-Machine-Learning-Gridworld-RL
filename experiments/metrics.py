"""Metric computation, aggregation, and config loading utilities for experiments."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = ROOT_DIR / "configs"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FAILURE_CASES_DIR = RESULTS_DIR / "failure_cases"


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_hyperparameters(path: str | Path | None = None) -> dict[str, Any]:
    return load_json(path or (CONFIGS_DIR / "hyperparameters.json"))


def load_seeds(path: str | Path | None = None) -> dict[str, Any]:
    return load_json(path or (CONFIGS_DIR / "seeds.json"))


@dataclass(frozen=True)
class EpisodeRecord:
    algorithm: str
    seed: int
    episode: int
    reward: float
    steps: int
    success: bool
    coins: int
    collision: bool
    timeout: bool
    environment: str = "original"
    eval_seed: int | None = None


def summarize_episode_records(records: Sequence[EpisodeRecord]) -> dict[str, float]:
    """Compute aggregate statistics over a sequence of episode records."""
    if not records:
        raise ValueError("Cannot summarize empty episode records")
    rewards = np.array([r.reward for r in records], dtype=np.float64)
    steps = np.array([r.steps for r in records], dtype=np.float64)
    success = np.array([float(r.success) for r in records], dtype=np.float64)
    coins = np.array([r.coins for r in records], dtype=np.float64)
    collision = np.array([float(r.collision) for r in records], dtype=np.float64)
    timeout = np.array([float(r.timeout) for r in records], dtype=np.float64)
    return {
        "episodes": float(len(records)),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": float(np.mean(success)),
        "mean_steps": float(np.mean(steps)),
        "std_steps": float(np.std(steps)),
        "mean_coins": float(np.mean(coins)),
        "collision_rate": float(np.mean(collision)),
        "timeout_rate": float(np.mean(timeout)),
    }


def summarize_by_algorithm(
    df: pd.DataFrame,
    *,
    group_cols: list[str] | None = None,
    training_metadata_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute episode-level and between-seed statistics grouped by algorithm (and optional env)."""
    cols = group_cols or ["algorithm"]
    seed_group_cols = cols + ["seed"]

    per_seed = (
        df.groupby(seed_group_cols, as_index=False)
        .agg(
            seed_episodes=("reward", "count"),
            seed_mean_reward=("reward", "mean"),
            seed_success_rate=("success", "mean"),
            seed_mean_steps=("steps", "mean"),
            seed_mean_coins=("coins", "mean"),
            seed_collision_rate=("collision", "mean"),
            seed_timeout_rate=("timeout", "mean"),
        )
    )

    overall = (
        df.groupby(cols, as_index=False)
        .agg(
            total_episodes=("reward", "count"),
            mean_reward=("reward", "mean"),
            std_reward=("reward", "std"),
            success_rate=("success", "mean"),
            mean_steps=("steps", "mean"),
            std_steps=("steps", "std"),
            mean_coins=("coins", "mean"),
            collision_rate=("collision", "mean"),
            timeout_rate=("timeout", "mean"),
        )
    )

    between_seed = (
        per_seed.groupby(cols, as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            between_seed_reward_std=("seed_mean_reward", lambda s: float(np.std(s, ddof=0))),
            between_seed_success_std=("seed_success_rate", lambda s: float(np.std(s, ddof=0))),
            between_seed_steps_std=("seed_mean_steps", lambda s: float(np.std(s, ddof=0))),
        )
    )

    summary = overall.merge(between_seed, on=cols, how="left")
    if training_metadata_df is not None and "algorithm" in cols:
        time_df = (
            training_metadata_df.groupby("algorithm", as_index=False)
            .agg(mean_training_time=("training_time", "mean"), std_training_time=("training_time", lambda s: float(np.std(s, ddof=0))))
        )
        summary = summary.merge(time_df, on="algorithm", how="left")
    return summary.fillna(0.0)
