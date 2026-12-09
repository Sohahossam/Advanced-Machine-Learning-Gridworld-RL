"""Identify, reproduce, and save actual observed agent failure cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import pandas as pd

from agents.policy_loader import load_policy
from environment.coin_maze import CoinMazeEnv
from environment.state_encoder import decode
from environment.transition_model import ACTION_NAMES

from .metrics import (
    CONFIGS_DIR,
    FAILURE_CASES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    load_hyperparameters,
)


def reproduce_episode(
    algorithm: str,
    seed: int,
    eval_seed: int,
    env_name: str,
    *,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Reproduce a single episode deterministically and return its full trajectory."""
    hp = load_hyperparameters()
    max_steps = int(hp["common"]["max_steps"])
    model_path = models_dir / algorithm / f"seed_{seed}.npz"
    agent = load_policy(model_path)
    env = CoinMazeEnv.from_config(CONFIGS_DIR / f"{env_name}.json", seed=eval_seed)

    state = env.reset(seed=eval_seed)
    trajectory: list[dict[str, Any]] = [
        {
            "step": 0,
            "state_idx": int(state),
            "decoded": list(decode(state)),
            "action": None,
            "reward": 0.0,
            "cumulative_reward": 0.0,
            "slipped": False,
        }
    ]

    total_reward = 0.0
    info: dict[str, Any] = {}
    for step_num in range(1, max_steps + 1):
        action = int(agent.select_action(state, explore=False))
        next_state, reward, done, info = env.step(action)
        total_reward += reward
        trajectory.append(
            {
                "step": step_num,
                "state_idx": int(next_state),
                "decoded": list(decode(next_state)),
                "action": ACTION_NAMES[action],
                "executed_action": ACTION_NAMES[int(info.get("executed_action", action))],
                "reward": float(reward),
                "cumulative_reward": float(total_reward),
                "slipped": bool(info.get("slipped", False)),
            }
        )
        state = next_state
        if done:
            break

    outcome = (
        "success"
        if info.get("success")
        else ("collision" if info.get("collision") else "timeout")
    )
    return {
        "environment": env_name,
        "algorithm": algorithm,
        "training_seed": int(seed),
        "eval_seed": int(eval_seed),
        "outcome": outcome,
        "total_reward": float(total_reward),
        "steps": len(trajectory) - 1,
        "coins_collected": int(info.get("coins", 0)),
        "trajectory": trajectory,
    }


def run_failure_analysis(
    *,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
    output_dir: Path = FAILURE_CASES_DIR,
) -> list[dict[str, Any]]:
    """Find real failure cases across evaluation and robustness runs and save reproducible traces."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []
    for name in ("evaluation_raw.csv", "robustness_raw.csv"):
        p = results_dir / name
        if p.exists():
            frames.append(pd.read_csv(p))
    if not frames:
        raise FileNotFoundError("Run evaluation and robustness scripts before failure_analysis.")

    all_df = pd.concat(frames, ignore_index=True)
    failures = all_df[~all_df["success"].astype(bool)].copy()

    selected_cases: list[dict[str, Any]] = []
    seen_categories: set[tuple[str, str]] = set()

    # Prioritize diverse failure categories (environment, algorithm, collision vs timeout)
    for _, row in failures.iterrows():
        key = (str(row["environment"]), str(row["algorithm"]))
        if key in seen_categories:
            continue
        seen_categories.add(key)
        case = reproduce_episode(
            algorithm=str(row["algorithm"]),
            seed=int(row["seed"]),
            eval_seed=int(row["eval_seed"]),
            env_name=str(row["environment"]),
            models_dir=models_dir,
        )
        selected_cases.append(case)
        if len(selected_cases) >= 6:
            break

    # Ensure both collision and timeout examples are represented if available
    outcomes_present = {c["outcome"] for c in selected_cases}
    for wanted_outcome in ("collision", "timeout"):
        if wanted_outcome not in outcomes_present:
            col_name = wanted_outcome
            subset = failures[failures[col_name].astype(bool)]
            if not subset.empty:
                row = subset.iloc[0]
                selected_cases.append(
                    reproduce_episode(
                        algorithm=str(row["algorithm"]),
                        seed=int(row["seed"]),
                        eval_seed=int(row["eval_seed"]),
                        env_name=str(row["environment"]),
                        models_dir=models_dir,
                    )
                )

    summary_rows = []
    for idx, case in enumerate(selected_cases, start=1):
        case_file = output_dir / f"failure_case_{idx}_{case['algorithm']}_{case['environment']}.json"
        with case_file.open("w", encoding="utf-8") as f:
            json.dump(case, f, indent=2)
        summary_rows.append(
            {
                "case_id": idx,
                "algorithm": case["algorithm"],
                "environment": case["environment"],
                "training_seed": case["training_seed"],
                "eval_seed": case["eval_seed"],
                "outcome": case["outcome"],
                "steps": case["steps"],
                "total_reward": case["total_reward"],
                "coins_collected": case["coins_collected"],
                "file": case_file.name,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "failure_cases_summary.csv", index=False)
    return selected_cases


def main() -> None:
    cases = run_failure_analysis()
    print(f"Identified and reproduced {len(cases)} failure cases:")
    for idx, case in enumerate(cases, start=1):
        print(
            f"  [{idx}] {case['algorithm']} (seed={case['training_seed']}) on {case['environment']} "
            f"-> {case['outcome']} in {case['steps']} steps, reward={case['total_reward']:.1f}"
        )


if __name__ == "__main__":
    main()
