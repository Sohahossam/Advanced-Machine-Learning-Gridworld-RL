"""Hyperparameter validation using independent validation seeds (zero evaluation leakage)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from agents.reinforce import REINFORCEAgent
from agents.value_iteration import ValueIterationAgent
from environment.coin_maze import CoinMazeEnv
from q_learning.experiments import evaluate_frozen_policy, train_across_seeds

from .metrics import CONFIGS_DIR, RESULTS_DIR, load_hyperparameters, load_seeds


def _evaluate_frozen(agent: Any, env_config_path: Path, seeds: list[int], max_steps: int) -> tuple[float, float]:
    rewards: list[float] = []
    successes: list[float] = []
    for s in seeds:
        env = CoinMazeEnv.from_config(env_config_path, seed=s)
        state = env.reset(seed=s)
        total = 0.0
        info: dict[str, Any] = {}
        for _ in range(max_steps):
            action = int(agent.select_action(state, explore=False))
            state, r, done, info = env.step(action)
            total += r
            if done:
                break
        rewards.append(total)
        successes.append(float(info.get("success", False)))
    return float(np.mean(rewards)), float(np.mean(successes))


def run_validation(
    *,
    episodes_rl: int = 8000,
    update_config: bool = False,
) -> pd.DataFrame:
    """Validate Value Iteration, Q-learning, and REINFORCE hyperparameters on validation seeds."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds_cfg = load_seeds()
    hp_cfg = load_hyperparameters()
    env_cfg_path = CONFIGS_DIR / "original.json"

    val_seeds: list[int] = [int(s) for s in seeds_cfg["validation_seeds"]]
    val_eval_episodes = int(seeds_cfg.get("validation_episodes", 50))
    max_steps = int(hp_cfg["common"]["max_steps"])
    gamma = float(hp_cfg["common"]["gamma"])

    rows: list[dict[str, Any]] = []

    # 1. Value Iteration validation (tolerance / gamma check)
    for tol in (1e-4, 1e-6, 1e-8):
        agent = ValueIterationAgent(gamma=gamma, tolerance=tol, max_iterations=10000, seed=val_seeds[0])
        meta = agent.train(CoinMazeEnv.from_config(env_cfg_path).reward_config)
        eval_seeds = [1000 + i for i in range(val_eval_episodes)]
        mean_r, succ = _evaluate_frozen(agent, env_cfg_path, eval_seeds, max_steps)
        rows.append(
            {
                "algorithm": "value_iteration",
                "config": json.dumps({"gamma": gamma, "tolerance": tol}),
                "mean_val_reward": mean_r,
                "val_success_rate": succ,
                "train_time": meta["training_time"],
                "iterations_or_episodes": meta["iterations"],
            }
        )

    # 2. Q-learning validation sweep
    q_candidates = [
        {"learning_rate": 0.05, "discount_factor": gamma, "epsilon": 1.0, "epsilon_decay": 0.999, "min_epsilon": 0.05},
        {"learning_rate": 0.10, "discount_factor": gamma, "epsilon": 1.0, "epsilon_decay": 0.999, "min_epsilon": 0.05},
        {"learning_rate": 0.15, "discount_factor": gamma, "epsilon": 1.0, "epsilon_decay": 0.999, "min_epsilon": 0.05},
        {"learning_rate": 0.20, "discount_factor": gamma, "epsilon": 1.0, "epsilon_decay": 0.9995, "min_epsilon": 0.05},
    ]
    for params in q_candidates:
        exp = train_across_seeds(
            lambda: CoinMazeEnv.from_config(env_cfg_path),
            (0, 1, 2, 3),
            episodes=episodes_rl,
            seeds=val_seeds,
            max_steps=max_steps,
            agent_parameters=params,
        )
        val_rewards, val_success = [], []
        for idx, run in enumerate(exp.runs):
            assert run.agent is not None
            metrics = evaluate_frozen_policy(
                run.agent,
                lambda: CoinMazeEnv.from_config(env_cfg_path),
                episodes=val_eval_episodes,
                seed_start=2000 + idx * val_eval_episodes,
                max_steps=max_steps,
            )
            val_rewards.extend(m.reward for m in metrics)
            val_success.extend(float(m.success) for m in metrics)
        rows.append(
            {
                "algorithm": "q_learning",
                "config": json.dumps(params),
                "mean_val_reward": float(np.mean(val_rewards)),
                "val_success_rate": float(np.mean(val_success)),
                "train_time": float(np.mean([r.training_time for r in exp.runs])),
                "iterations_or_episodes": episodes_rl,
            }
        )

    # 3. REINFORCE validation sweep
    rf_candidates = [
        {"learning_rate": 0.001, "use_baseline": True, "entropy_coef": 0.01},
        {"learning_rate": 0.005, "use_baseline": True, "entropy_coef": 0.01},
        {"learning_rate": 0.01, "use_baseline": True, "entropy_coef": 0.01},
        {"learning_rate": 0.02, "use_baseline": True, "entropy_coef": 0.005},
    ]
    for params in rf_candidates:
        val_rewards, val_success, times = [], [], []
        for idx, seed in enumerate(val_seeds):
            agent = REINFORCEAgent(
                learning_rate=params["learning_rate"],
                gamma=gamma,
                use_baseline=params["use_baseline"],
                entropy_coef=params["entropy_coef"],
                seed=seed,
            )
            agent.train(
                lambda: CoinMazeEnv.from_config(env_cfg_path),
                episodes=episodes_rl,
                max_steps=max_steps,
            )
            times.append(agent.training_time)
            eval_seeds = [3000 + idx * val_eval_episodes + k for k in range(val_eval_episodes)]
            mr, sr = _evaluate_frozen(agent, env_cfg_path, eval_seeds, max_steps)
            val_rewards.append(mr)
            val_success.append(sr)
        rows.append(
            {
                "algorithm": "reinforce",
                "config": json.dumps(params),
                "mean_val_reward": float(np.mean(val_rewards)),
                "val_success_rate": float(np.mean(val_success)),
                "train_time": float(np.mean(times)),
                "iterations_or_episodes": episodes_rl,
            }
        )

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "validation_results.csv"
    df.to_csv(out_csv, index=False)

    if update_config:
        best_q = df[df["algorithm"] == "q_learning"].sort_values(
            ["val_success_rate", "mean_val_reward"], ascending=False
        ).iloc[0]
        best_rf = df[df["algorithm"] == "reinforce"].sort_values(
            ["val_success_rate", "mean_val_reward"], ascending=False
        ).iloc[0]
        q_best_params = json.loads(best_q["config"])
        rf_best_params = json.loads(best_rf["config"])
        hp_cfg["q_learning"].update(
            {
                "learning_rate": q_best_params["learning_rate"],
                "epsilon": q_best_params["epsilon"],
                "epsilon_min": q_best_params["min_epsilon"],
                "epsilon_decay": q_best_params["epsilon_decay"],
            }
        )
        hp_cfg["reinforce"].update(
            {
                "learning_rate": rf_best_params["learning_rate"],
                "use_baseline": rf_best_params["use_baseline"],
                "entropy_coef": rf_best_params["entropy_coef"],
            }
        )
        with (CONFIGS_DIR / "hyperparameters.json").open("w", encoding="utf-8") as f:
            json.dump(hp_cfg, f, indent=2)

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate RL hyperparameters on Coin Maze.")
    parser.add_argument("--episodes", type=int, default=8000, help="Validation episodes per RL seed")
    parser.add_argument("--update-config", action="store_true", help="Write best validated hyperparameters to configs/hyperparameters.json")
    args = parser.parse_args()
    df = run_validation(episodes_rl=args.episodes, update_config=args.update_config)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
