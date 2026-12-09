"""Generate all 10 required experimental figures from actual CSVs, saved models, and failure traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
import pandas as pd

from agents.policy_loader import discover_models, load_policy
from environment.coin_maze import CoinMazeEnv
from environment.state_encoder import COIN_BIT, N, PATROLS, decode, encode
from environment.transition_model import GOAL, OBS_AT, WALLS

from .metrics import (
    CONFIGS_DIR,
    FAILURE_CASES_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
)

ALGO_LABELS = {
    "value_iteration": "Value Iteration",
    "q_learning": "Q-learning",
    "reinforce": "REINFORCE",
}
ALGO_COLORS = {
    "value_iteration": "#1f77b4",
    "q_learning": "#2ca02c",
    "reinforce": "#d62728",
}
ARROWS = {0: "↑", 1: "↓", 2: "←", 3: "→"}


def _plot_training_convergence(history_df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for algo in ("q_learning", "reinforce"):
        sub = history_df[history_df["algorithm"] == algo]
        if sub.empty:
            continue
        # Smooth per-seed then aggregate mean +/- std across seeds
        smoothed_frames = []
        for seed, grp in sub.groupby("seed"):
            grp = grp.sort_values("episode").copy()
            window = max(20, len(grp) // 40)
            grp["smooth_reward"] = grp["reward"].rolling(window=window, min_periods=1).mean()
            smoothed_frames.append(grp[["episode", "smooth_reward"]])
        merged = pd.concat(smoothed_frames, ignore_index=True)
        agg = merged.groupby("episode")["smooth_reward"].agg(["mean", "std"]).reset_index()
        agg["std"] = agg["std"].fillna(0.0)
        color = ALGO_COLORS[algo]
        ax.plot(agg["episode"], agg["mean"], label=ALGO_LABELS[algo], color=color, linewidth=2)
        ax.fill_between(
            agg["episode"],
            agg["mean"] - agg["std"],
            agg["mean"] + agg["std"],
            color=color,
            alpha=0.2,
        )

    ax.set_title("Training Convergence (Smoothed Mean Reward ± 1 Std Across 5 Seeds)")
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Episode Reward")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_convergence.png", dpi=150)
    plt.close(fig)


def _plot_bellman_convergence(bellman_df: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sub = bellman_df[bellman_df["seed"] == bellman_df["seed"].min()].sort_values("iteration")
    ax.semilogy(sub["iteration"], np.maximum(sub["delta"], 1e-12), marker="o", linewidth=2, color="#1f77b4")
    ax.set_title("Value Iteration Bellman Residual Convergence")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max |V_new - V| (log scale)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "bellman_convergence.png", dpi=150)
    plt.close(fig)


def _plot_bar_metric(
    summary_df: pd.DataFrame,
    metric: str,
    err_col: str | None,
    title: str,
    ylabel: str,
    out_path: Path,
    ylim: tuple[float, float] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    algos = [a for a in ("value_iteration", "q_learning", "reinforce") if a in set(summary_df["algorithm"])]
    ordered = summary_df.set_index("algorithm").loc[algos].reset_index()
    x = np.arange(len(ordered))
    vals = ordered[metric].to_numpy(dtype=float)
    errs = ordered[err_col].to_numpy(dtype=float) if err_col and err_col in ordered else None
    colors = [ALGO_COLORS[a] for a in ordered["algorithm"]]
    labels = [ALGO_LABELS[a] for a in ordered["algorithm"]]

    bars = ax.bar(x, vals, yerr=errs, capsize=5, color=colors, alpha=0.88, width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.3f}" if abs(val) <= 1.5 else f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_policy_heatmaps(models_dir: Path, out_dir: Path) -> None:
    discovered = discover_models(models_dir)
    algos = [a for a in ("value_iteration", "q_learning", "reinforce") if a in discovered]
    fig, axes = plt.subplots(1, len(algos), figsize=(5 * len(algos), 4.8))
    if len(algos) == 1:
        axes = [axes]

    phase, mask = 0, 0
    for ax, algo in zip(axes, algos):
        first_seed = sorted(discovered[algo])[0]
        agent = load_policy(discovered[algo][first_seed])
        grid = np.full((N, N), np.nan)
        for r in range(N):
            for c in range(N):
                if (r, c) not in WALLS:
                    grid[r, c] = agent.state_value(encode(r, c, phase, mask))
        im = ax.imshow(grid, cmap="viridis")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for r in range(N):
            for c in range(N):
                if (r, c) in WALLS:
                    ax.text(c, r, "#", ha="center", va="center", color="white", weight="bold")
                elif (r, c) == GOAL:
                    ax.text(c, r, "G", ha="center", va="center", color="white", weight="bold")
                else:
                    act = int(agent.select_action(encode(r, c, phase, mask), explore=False))
                    ax.text(c, r, ARROWS[act], ha="center", va="center", color="white", fontsize=13)
        ax.set_title(f"{ALGO_LABELS[algo]} (seed={first_seed})\nphase={phase}, mask=000")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(out_dir / "policy_heatmap.png", dpi=150)
    plt.close(fig)


def _plot_robustness(robust_df: pd.DataFrame, out_dir: Path) -> None:
    envs = [e for e in ("original", "unseen_starts", "stochastic", "modified_rewards") if e in set(robust_df["environment"])]
    algos = [a for a in ("value_iteration", "q_learning", "reinforce") if a in set(robust_df["algorithm"])]

    for metric, err_col, fname, title, ylabel in (
        ("success_rate", "between_seed_success_std", "robustness_success.png", "Robustness: Success Rate Across Environment Variants", "Success Rate"),
        ("mean_reward", "between_seed_reward_std", "robustness_rewards.png", "Robustness: Mean Reward Across Environment Variants", "Mean Reward"),
    ):
        fig, ax = plt.subplots(figsize=(9.5, 5))
        x = np.arange(len(envs))
        width = 0.25
        for idx, algo in enumerate(algos):
            sub = robust_df[robust_df["algorithm"] == algo].set_index("environment").reindex(envs)
            vals = sub[metric].to_numpy(dtype=float)
            errs = sub[err_col].to_numpy(dtype=float)
            offset = (idx - (len(algos) - 1) / 2) * width
            ax.bar(x + offset, vals, width=width, yerr=errs, capsize=3, label=ALGO_LABELS[algo], color=ALGO_COLORS[algo], alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels([e.replace("_", "\n") for e in envs])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if metric == "success_rate":
            ax.set_ylim(0.0, 1.18)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper center", ncol=3, frameon=True)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=150)
        plt.close(fig)


def _draw_grid_trajectory(ax: Any, coords: list[tuple[int, int]], title: str, color: str) -> None:
    ax.set_xlim(0, N)
    ax.set_ylim(N, 0)
    ax.set_aspect("equal")
    ax.set_xticks(range(N + 1))
    ax.set_yticks(range(N + 1))
    ax.tick_params(labelbottom=False, labelleft=False, length=0)
    ax.grid(True, color="#cccccc")
    for wr, wc in WALLS:
        ax.add_patch(Rectangle((wc, wr), 1, 1, color="#4a4a4a"))
    ax.add_patch(Rectangle((GOAL[1], GOAL[0]), 1, 1, color="#4caf50"))
    ax.text(GOAL[1] + 0.5, GOAL[0] + 0.5, "G", ha="center", va="center", color="white", weight="bold")
    for cr, cc in COIN_BIT:
        ax.add_patch(Circle((cc + 0.5, cr + 0.5), 0.18, color="#ffc107"))
    for path in PATROLS:
        ax.plot([p[1] + 0.5 for p in path], [p[0] + 0.5 for p in path], "--", color="#e53935", alpha=0.35)
    for orow, ocol in OBS_AT[0]:
        ax.add_patch(Rectangle((ocol + 0.2, orow + 0.2), 0.6, 0.6, color="#e53935", alpha=0.35))
    if coords:
        xs = [c + 0.5 for _, c in coords]
        ys = [r + 0.5 for r, _ in coords]
        ax.plot(xs, ys, "-o", color=color, linewidth=2.2, markersize=4)
        ax.scatter([xs[0]], [ys[0]], color="black", s=50, zorder=5, label="Start")
        ax.scatter([xs[-1]], [ys[-1]], color=color, marker="*", s=110, zorder=6, label="End")
    ax.set_title(title, fontsize=10)


def _plot_agent_trajectories(models_dir: Path, out_dir: Path) -> None:
    discovered = discover_models(models_dir)
    algos = [a for a in ("value_iteration", "q_learning", "reinforce") if a in discovered]
    fig, axes = plt.subplots(1, len(algos), figsize=(4.8 * len(algos), 4.8))
    if len(algos) == 1:
        axes = [axes]

    for ax, algo in zip(axes, algos):
        seed = sorted(discovered[algo])[0]
        agent = load_policy(discovered[algo][seed])
        env = CoinMazeEnv.from_config(CONFIGS_DIR / "original.json", seed=seed)
        s = env.reset(seed=seed)
        r0, c0, _, _ = decode(s)
        coords = [(r0, c0)]
        tot_r = 0.0
        info: dict[str, Any] = {}
        for _ in range(100):
            a = int(agent.select_action(s, explore=False))
            s, r, done, info = env.step(a)
            rr, cc, _, _ = decode(s)
            coords.append((rr, cc))
            tot_r += r
            if done:
                break
        _draw_grid_trajectory(
            ax,
            coords,
            f"{ALGO_LABELS[algo]} (seed={seed})\nsteps={len(coords)-1}, reward={tot_r:.1f}, coins={info.get('coins', 0)}/3",
            ALGO_COLORS[algo],
        )

    fig.tight_layout()
    fig.savefig(out_dir / "agent_trajectories.png", dpi=150)
    plt.close(fig)


def _plot_failure_cases(failure_dir: Path, out_dir: Path) -> None:
    case_files = sorted(failure_dir.glob("failure_case_*.json"))[:4]
    if not case_files:
        return
    cols = min(2, len(case_files))
    rows = int(np.ceil(len(case_files) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.8 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, cf in zip(axes_flat, case_files):
        with cf.open("r", encoding="utf-8") as f:
            case = json.load(f)
        coords = [(int(item["decoded"][0]), int(item["decoded"][1])) for item in case["trajectory"]]
        title = (
            f"{ALGO_LABELS.get(case['algorithm'], case['algorithm'])} on {case['environment']}\n"
            f"seed={case['training_seed']}, outcome={case['outcome']} ({case['steps']} steps, R={case['total_reward']:.1f})"
        )
        _draw_grid_trajectory(ax, coords, title, ALGO_COLORS.get(case["algorithm"], "#333333"))

    for ax in axes_flat[len(case_files):]:
        ax.axis("off")

    fig.suptitle("Observed Agent Failure Cases", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "failure_cases.png", dpi=150)
    plt.close(fig)


def generate_all_plots(
    *,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    failure_dir: Path = FAILURE_CASES_DIR,
) -> list[Path]:
    """Generate all 10 required plots and return their paths."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    history_df = pd.read_csv(results_dir / "training_history.csv")
    bellman_df = pd.read_csv(results_dir / "bellman_history.csv")
    summary_df = pd.read_csv(results_dir / "comparison_summary.csv")
    robust_df = pd.read_csv(results_dir / "robustness_summary.csv")

    _plot_training_convergence(history_df, figures_dir)
    _plot_bellman_convergence(bellman_df, figures_dir)
    _plot_bar_metric(
        summary_df,
        "success_rate",
        "between_seed_success_std",
        "Evaluation Success Rate (Original Environment, Frozen Policies)",
        "Success Rate",
        figures_dir / "success_rate.png",
        ylim=(0.0, 1.12),
    )
    _plot_bar_metric(
        summary_df,
        "mean_reward",
        "between_seed_reward_std",
        "Evaluation Mean Episode Reward (Frozen Policies)",
        "Mean Episode Reward",
        figures_dir / "average_reward.png",
    )
    _plot_bar_metric(
        summary_df,
        "mean_training_time",
        "std_training_time",
        "Training / Planning Wall-Clock Time (Mean Across 5 Seeds)",
        "Time (seconds)",
        figures_dir / "training_time.png",
    )
    _plot_policy_heatmaps(models_dir, figures_dir)
    _plot_robustness(robust_df, figures_dir)
    _plot_agent_trajectories(models_dir, figures_dir)
    _plot_failure_cases(failure_dir, figures_dir)

    return sorted(figures_dir.glob("*.png"))


def main() -> None:
    paths = generate_all_plots()
    print(f"Generated {len(paths)} figures in {FIGURES_DIR}:")
    for p in paths:
        print(" ", p.name)


if __name__ == "__main__":
    main()
