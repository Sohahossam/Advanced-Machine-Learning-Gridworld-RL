"""Interactive performance comparison dashboard for Coin Maze RL results."""

from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_dashboard_figure(results_dir: Path = RESULTS_DIR, out_path: Path | None = None) -> Path | None:
    """Create a 2x2 summary dashboard comparing accuracy, rewards, time, and robustness."""
    comp_path = results_dir / "comparison_summary.csv"
    rob_path = results_dir / "robustness_summary.csv"
    if not comp_path.exists() or not rob_path.exists():
        raise FileNotFoundError("Run evaluate.py and robustness.py before launching the dashboard.")

    comp_df = pd.read_csv(comp_path)
    rob_df = pd.read_csv(rob_path)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Panel 1: Original Success Rate
    axes[0, 0].bar(comp_df["algorithm"], comp_df["success_rate"], color=["#1f77b4", "#2ca02c", "#d62728"])
    axes[0, 0].set_title("Original Evaluation Success Rate")
    axes[0, 0].set_ylim(0, 1.1)
    axes[0, 0].grid(axis="y", alpha=0.3)

    # Panel 2: Original Mean Reward
    axes[0, 1].bar(comp_df["algorithm"], comp_df["mean_reward"], color=["#1f77b4", "#2ca02c", "#d62728"])
    axes[0, 1].set_title("Original Evaluation Mean Reward")
    axes[0, 1].grid(axis="y", alpha=0.3)

    # Panel 3: Training Time
    axes[1, 0].bar(comp_df["algorithm"], comp_df["mean_training_time"], color=["#1f77b4", "#2ca02c", "#d62728"])
    axes[1, 0].set_title("Mean Training / Planning Time (s)")
    axes[1, 0].grid(axis="y", alpha=0.3)

    # Panel 4: Robustness Heatmap / Pivot
    pivot = rob_df.pivot(index="environment", columns="algorithm", values="success_rate")
    pivot.plot(kind="bar", ax=axes[1, 1])
    axes[1, 1].set_title("Success Rate Across Environment Variants")
    axes[1, 1].set_ylim(0, 1.1)
    axes[1, 1].tick_params(axis="x", rotation=15)
    axes[1, 1].grid(axis="y", alpha=0.3)

    fig.suptitle("AIE322 Coin Maze RL — Performance Dashboard", fontsize=14, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path
    plt.show()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Display or export the Coin Maze RL comparison dashboard.")
    parser.add_argument("--save", default=None, help="Optional PNG path to export dashboard without GUI window")
    args = parser.parse_args()
    out = Path(args.save) if args.save else None
    build_dashboard_figure(out_path=out)


if __name__ == "__main__":
    main()
