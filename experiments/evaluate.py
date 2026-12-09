"""Evaluate frozen saved policies on the original Coin Maze environment."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any
import pandas as pd

from agents.policy_loader import discover_models, load_policy
from environment.coin_maze import CoinMazeEnv

from .metrics import (
    CONFIGS_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    load_hyperparameters,
    load_seeds,
    summarize_by_algorithm,
)


def evaluate_models_on_env(
    *,
    env_config_path: Path,
    env_name: str,
    episodes_per_policy: int,
    seed_start: int,
    models_dir: Path = MODELS_DIR,
    max_steps: int | None = None,
) -> pd.DataFrame:
    """Run frozen evaluation episodes across all discovered saved policies."""
    discovered = discover_models(models_dir=models_dir)
    if not discovered:
        raise FileNotFoundError(f"No saved policies found in {models_dir}")

    hp = load_hyperparameters()
    steps_limit = int(max_steps or hp["common"]["max_steps"])

    raw_rows: list[dict[str, Any]] = []
    episode_counter = 0

    for algo, seed_map in discovered.items():
        for seed, model_path in seed_map.items():
            agent = load_policy(model_path)
            env = CoinMazeEnv.from_config(env_config_path)
            for ep_idx in range(1, episodes_per_policy + 1):
                eval_seed = seed_start + episode_counter
                episode_counter += 1
                state = env.reset(seed=eval_seed)
                total_reward = 0.0
                steps = 0
                info: dict[str, Any] = {}
                for steps in range(1, steps_limit + 1):
                    action = int(agent.select_action(state, explore=False))
                    state, reward, done, info = env.step(action)
                    total_reward += reward
                    if done:
                        break
                raw_rows.append(
                    {
                        "environment": env_name,
                        "algorithm": algo,
                        "seed": seed,
                        "episode": ep_idx,
                        "eval_seed": eval_seed,
                        "reward": float(total_reward),
                        "steps": int(steps),
                        "success": bool(info.get("success", False)),
                        "coins": int(info.get("coins", 0)),
                        "collision": bool(info.get("collision", False)),
                        "timeout": bool(info.get("timeout", False)),
                    }
                )

    return pd.DataFrame(raw_rows)


def run_evaluation(
    *,
    episodes_per_policy: int | None = None,
    models_dir: Path | None = None,
    results_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run held-out evaluation on original environment (6,000+ episodes total)."""
    out_results = results_dir or RESULTS_DIR
    out_results.mkdir(parents=True, exist_ok=True)
    seeds_cfg = load_seeds()
    n_episodes = int(episodes_per_policy or seeds_cfg["evaluation_episodes_per_policy"])
    seed_start = int(seeds_cfg["evaluation_seed_start"])

    raw_df = evaluate_models_on_env(
        env_config_path=CONFIGS_DIR / "original.json",
        env_name="original",
        episodes_per_policy=n_episodes,
        seed_start=seed_start,
        models_dir=models_dir or MODELS_DIR,
    )

    meta_path = out_results / "training_metadata.csv"
    meta_df = pd.read_csv(meta_path) if meta_path.exists() else None
    summary_df = summarize_by_algorithm(
        raw_df, group_cols=["algorithm"], training_metadata_df=meta_df
    )

    raw_df.to_csv(out_results / "evaluation_raw.csv", index=False)
    summary_df.to_csv(out_results / "comparison_summary.csv", index=False)
    return raw_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen Coin Maze policies on original environment.")
    parser.add_argument("--episodes", type=int, default=None, help="Episodes per saved policy")
    args = parser.parse_args()
    raw_df, summary_df = run_evaluation(episodes_per_policy=args.episodes)
    print(f"Evaluated {len(raw_df)} total held-out episodes.")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
