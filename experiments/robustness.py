"""Robustness evaluation of frozen policies on unseen environment variants."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from .evaluate import evaluate_models_on_env
from .metrics import (
    CONFIGS_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    load_seeds,
    summarize_by_algorithm,
)

ROBUSTNESS_VARIANTS: tuple[str, ...] = (
    "unseen_starts",
    "stochastic",
    "modified_rewards",
)


def run_robustness(
    *,
    episodes_per_policy: int | None = None,
    models_dir: Path | None = None,
    results_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all frozen policies on unseen_starts, stochastic, and modified_rewards."""
    out_results = results_dir or RESULTS_DIR
    out_results.mkdir(parents=True, exist_ok=True)
    seeds_cfg = load_seeds()
    n_episodes = int(episodes_per_policy or seeds_cfg["robustness_episodes_per_policy"])
    base_seed = int(seeds_cfg["robustness_seed_start"])

    frames: list[pd.DataFrame] = []
    for idx, variant in enumerate(ROBUSTNESS_VARIANTS):
        cfg_path = CONFIGS_DIR / f"{variant}.json"
        df = evaluate_models_on_env(
            env_config_path=cfg_path,
            env_name=variant,
            episodes_per_policy=n_episodes,
            seed_start=base_seed + idx * 100_000,
            models_dir=models_dir or MODELS_DIR,
        )
        frames.append(df)

    raw_df = pd.concat(frames, ignore_index=True)

    # Also include original evaluation summary alongside unseen variants if present
    eval_raw_path = out_results / "evaluation_raw.csv"
    combined_for_summary = raw_df
    if eval_raw_path.exists():
        orig_df = pd.read_csv(eval_raw_path)
        combined_for_summary = pd.concat([orig_df, raw_df], ignore_index=True)

    summary_df = summarize_by_algorithm(
        combined_for_summary,
        group_cols=["environment", "algorithm"],
    )

    raw_df.to_csv(out_results / "robustness_raw.csv", index=False)
    summary_df.to_csv(out_results / "robustness_summary.csv", index=False)
    return raw_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run robustness evaluation across unseen Coin Maze variants.")
    parser.add_argument("--episodes", type=int, default=None, help="Episodes per policy per variant")
    args = parser.parse_args()
    raw_df, summary_df = run_robustness(episodes_per_policy=args.episodes)
    print(f"Evaluated {len(raw_df)} total robustness episodes.")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
