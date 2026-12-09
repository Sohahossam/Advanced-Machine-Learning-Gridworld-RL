"""Unified training script for Value Iteration, Q-learning, and REINFORCE across 5 seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import pandas as pd

from agents.reinforce import REINFORCEAgent
from agents.value_iteration import ValueIterationAgent
from environment.coin_maze import CoinMazeEnv
from q_learning.experiments import train_across_seeds

from .metrics import CONFIGS_DIR, MODELS_DIR, RESULTS_DIR, load_hyperparameters, load_seeds


def run_training(
    *,
    episodes_override: int | None = None,
    models_dir: Path | None = None,
    results_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train all three algorithms across 5 independent seeds and persist 15 saved policies."""
    out_models = models_dir or MODELS_DIR
    out_results = results_dir or RESULTS_DIR
    out_results.mkdir(parents=True, exist_ok=True)
    out_models.mkdir(parents=True, exist_ok=True)

    hp = load_hyperparameters()
    seeds_cfg = load_seeds()
    seeds: list[int] = [int(s) for s in seeds_cfg["training_seeds"]]
    env_cfg_path = CONFIGS_DIR / "original.json"

    gamma = float(hp["common"]["gamma"])
    max_steps = int(hp["common"]["max_steps"])

    history_rows: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []
    bellman_rows: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Value Iteration (5 seeds)
    # ------------------------------------------------------------------
    vi_cfg = hp["value_iteration"]
    vi_tol = float(vi_cfg["tolerance"])
    vi_max_iters = int(vi_cfg["max_iterations"])
    base_env = CoinMazeEnv.from_config(env_cfg_path)

    for seed in seeds:
        vi_agent = ValueIterationAgent(
            gamma=gamma,
            tolerance=vi_tol,
            max_iterations=vi_max_iters,
            seed=seed,
            reward_config=base_env.reward_config,
        )
        vi_meta = vi_agent.train()
        model_path = out_models / "value_iteration" / f"seed_{seed}.npz"
        vi_agent.save(model_path)

        metadata_rows.append(
            {
                "algorithm": "value_iteration",
                "seed": seed,
                "training_time": vi_meta["training_time"],
                "episodes_or_iterations": vi_meta["iterations"],
                "hyperparameters": json.dumps({"gamma": gamma, "tolerance": vi_tol}),
                "model_path": str(model_path.relative_to(out_models.parent)) if out_models.parent in model_path.parents else str(model_path),
            }
        )
        for it_idx, delta in enumerate(vi_agent.deltas, start=1):
            bellman_rows.append({"seed": seed, "iteration": it_idx, "delta": delta})

        # Roll out one deterministic episode from standard start for unified history summary
        eval_env = CoinMazeEnv.from_config(env_cfg_path, seed=seed)
        state = eval_env.reset(seed=seed)
        tot_r = 0.0
        steps = 0
        info: dict[str, Any] = {}
        for steps in range(1, max_steps + 1):
            action = vi_agent.select_action(state, explore=False)
            state, r, done, info = eval_env.step(action)
            tot_r += r
            if done:
                break
        history_rows.append(
            {
                "algorithm": "value_iteration",
                "seed": seed,
                "episode": 1,
                "reward": tot_r,
                "steps": steps,
                "success": bool(info.get("success", False)),
                "coins": int(info.get("coins", 0)),
                "collision": bool(info.get("collision", False)),
                "timeout": bool(info.get("timeout", False)),
            }
        )

    # ------------------------------------------------------------------
    # 2. Q-learning (5 seeds)
    # ------------------------------------------------------------------
    ql_cfg = hp["q_learning"]
    ql_episodes = int(episodes_override or ql_cfg["episodes"])
    ql_params = {
        "learning_rate": float(ql_cfg["learning_rate"]),
        "discount_factor": gamma,
        "epsilon": float(ql_cfg["epsilon"]),
        "epsilon_decay": float(ql_cfg["epsilon_decay"]),
        "min_epsilon": float(ql_cfg["epsilon_min"]),
    }

    ql_experiment = train_across_seeds(
        lambda: CoinMazeEnv.from_config(env_cfg_path),
        (0, 1, 2, 3),
        episodes=ql_episodes,
        seeds=seeds,
        max_steps=max_steps,
        agent_parameters=ql_params,
    )

    for run in ql_experiment.runs:
        assert run.agent is not None
        model_path = out_models / "q_learning" / f"seed_{run.seed}.npz"
        run.agent.save(model_path)
        metadata_rows.append(
            {
                "algorithm": "q_learning",
                "seed": run.seed,
                "training_time": run.training_time,
                "episodes_or_iterations": ql_episodes,
                "hyperparameters": json.dumps(ql_params),
                "model_path": str(model_path.relative_to(out_models.parent)) if out_models.parent in model_path.parents else str(model_path),
            }
        )
        for m in run.metrics:
            history_rows.append(
                {
                    "algorithm": "q_learning",
                    "seed": run.seed,
                    "episode": m.episode,
                    "reward": m.reward,
                    "steps": m.steps,
                    "success": m.success,
                    "coins": m.coins,
                    "collision": m.collision,
                    "timeout": m.timeout,
                }
            )

    # ------------------------------------------------------------------
    # 3. REINFORCE (5 seeds)
    # ------------------------------------------------------------------
    rf_cfg = hp["reinforce"]
    rf_episodes = int(episodes_override or rf_cfg["episodes"])
    rf_params = {
        "learning_rate": float(rf_cfg["learning_rate"]),
        "gamma": gamma,
        "use_baseline": bool(rf_cfg.get("use_baseline", True)),
        "entropy_coef": float(rf_cfg.get("entropy_coef", 0.01)),
    }

    for seed in seeds:
        rf_agent = REINFORCEAgent(
            learning_rate=rf_params["learning_rate"],
            gamma=rf_params["gamma"],
            use_baseline=rf_params["use_baseline"],
            entropy_coef=rf_params["entropy_coef"],
            seed=seed,
        )
        ep_history = rf_agent.train(
            lambda: CoinMazeEnv.from_config(env_cfg_path),
            episodes=rf_episodes,
            max_steps=max_steps,
        )
        model_path = out_models / "reinforce" / f"seed_{seed}.npz"
        rf_agent.save(model_path)

        metadata_rows.append(
            {
                "algorithm": "reinforce",
                "seed": seed,
                "training_time": rf_agent.training_time,
                "episodes_or_iterations": rf_episodes,
                "hyperparameters": json.dumps(rf_params),
                "model_path": str(model_path.relative_to(out_models.parent)) if out_models.parent in model_path.parents else str(model_path),
            }
        )
        for row in ep_history:
            history_rows.append(
                {
                    "algorithm": "reinforce",
                    "seed": seed,
                    **row,
                }
            )

    history_df = pd.DataFrame(history_rows)
    metadata_df = pd.DataFrame(metadata_rows)
    bellman_df = pd.DataFrame(bellman_rows)

    history_df.to_csv(out_results / "training_history.csv", index=False)
    metadata_df.to_csv(out_results / "training_metadata.csv", index=False)
    bellman_df.to_csv(out_results / "bellman_history.csv", index=False)

    return history_df, metadata_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Value Iteration, Q-learning, and REINFORCE across 5 seeds.")
    parser.add_argument("--episodes", type=int, default=None, help="Override RL training episodes")
    args = parser.parse_args()
    _, metadata_df = run_training(episodes_override=args.episodes)
    print(metadata_df.to_string(index=False))


if __name__ == "__main__":
    main()
