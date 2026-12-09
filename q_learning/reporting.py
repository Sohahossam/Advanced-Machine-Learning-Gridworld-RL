from __future__ import annotations

import csv
import html
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, pstdev

from .experiments import EpisodeMetrics, TrainingExperiment


@dataclass(frozen=True)
class AlgorithmSummary:
    algorithm: str
    mean_reward: float
    reward_std_dev: float
    success_rate: float
    mean_steps: float


@dataclass(frozen=True)
class BetweenSeedSummary:
    algorithm: str
    n_seeds: int
    mean_reward: float
    between_seed_reward_std: float
    mean_success_rate: float
    between_seed_success_std: float
    mean_steps: float
    between_seed_steps_std: float
    mean_training_time: float
    total_episodes: int


def summarize_between_seeds(
    algorithm: str,
    experiment: TrainingExperiment,
) -> BetweenSeedSummary:
    """Compute between-seed mean and std across independent seed runs."""
    if not experiment.runs:
        raise ValueError("experiment must contain at least one run")
    seed_rewards = [fmean(m.reward for m in run.metrics) for run in experiment.runs]
    seed_success = [fmean(float(m.success) for m in run.metrics) for run in experiment.runs]
    seed_steps = [fmean(m.steps for m in run.metrics) for run in experiment.runs]
    seed_times = [run.training_time for run in experiment.runs]
    total_episodes = sum(len(run.metrics) for run in experiment.runs)
    return BetweenSeedSummary(
        algorithm=algorithm,
        n_seeds=len(experiment.runs),
        mean_reward=fmean(seed_rewards),
        between_seed_reward_std=pstdev(seed_rewards),
        mean_success_rate=fmean(seed_success),
        between_seed_success_std=pstdev(seed_success),
        mean_steps=fmean(seed_steps),
        between_seed_steps_std=pstdev(seed_steps),
        mean_training_time=fmean(seed_times),
        total_episodes=total_episodes,
    )


def compute_convergence_bands(
    experiment: TrainingExperiment,
) -> list[dict[str, float | int]]:
    """Compute per-episode mean and between-seed std bands."""
    if not experiment.runs:
        raise ValueError("experiment must contain at least one run")
    episode_count = len(experiment.runs[0].metrics)
    if any(len(run.metrics) != episode_count for run in experiment.runs):
        raise ValueError("all runs must contain the same number of episodes")
    rows: list[dict[str, float | int]] = []
    for idx in range(episode_count):
        ep_metrics = [run.metrics[idx] for run in experiment.runs]
        rewards = [m.reward for m in ep_metrics]
        successes = [float(m.success) for m in ep_metrics]
        mean_r = fmean(rewards)
        std_r = pstdev(rewards)
        rows.append(
            {
                "episode": idx + 1,
                "mean_reward": mean_r,
                "std_reward": std_r,
                "lower_reward": mean_r - std_r,
                "upper_reward": mean_r + std_r,
                "success_rate": fmean(successes),
                "std_success_rate": pstdev(successes),
            }
        )
    return rows


def write_between_seed_summary_csv(
    path: str | Path,
    summaries: Sequence[BetweenSeedSummary],
) -> None:
    """Export between-seed statistics to CSV."""
    with Path(path).open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "algorithm",
                "n_seeds",
                "mean_reward",
                "between_seed_reward_std",
                "mean_success_rate",
                "between_seed_success_std",
                "mean_steps",
                "between_seed_steps_std",
                "mean_training_time",
                "total_episodes",
            ]
        )
        for s in summaries:
            writer.writerow(
                [
                    s.algorithm,
                    s.n_seeds,
                    s.mean_reward,
                    s.between_seed_reward_std,
                    s.mean_success_rate,
                    s.between_seed_success_std,
                    s.mean_steps,
                    s.between_seed_steps_std,
                    s.mean_training_time,
                    s.total_episodes,
                ]
            )


def compare_algorithms(
    results: Mapping[str, Sequence[EpisodeMetrics] | TrainingExperiment],
) -> list[AlgorithmSummary]:
    """Summarize episode-level results from any algorithms under shared conditions."""
    summaries = []
    for algorithm, algorithm_results in results.items():
        if isinstance(algorithm_results, TrainingExperiment):
            episodes = [
                metric
                for run in algorithm_results.runs
                for metric in run.metrics
            ]
        else:
            episodes = algorithm_results
        if not episodes:
            raise ValueError(f"{algorithm!r} has no episode results")
        rewards = [episode.reward for episode in episodes]
        summaries.append(
            AlgorithmSummary(
                algorithm=algorithm,
                mean_reward=fmean(rewards),
                reward_std_dev=pstdev(rewards),
                success_rate=fmean(float(episode.success) for episode in episodes),
                mean_steps=fmean(episode.steps for episode in episodes),
            )
        )
    return summaries


def write_comparison_svg(
    path: str | Path,
    summaries: Sequence[AlgorithmSummary],
    *,
    metric: str = "mean_reward",
    width: int = 800,
    height: int = 450,
) -> None:
    """Write a dependency-free comparison chart for reward, success, or episode length."""
    metric_labels = {
        "mean_reward": "Mean reward",
        "success_rate": "Success rate",
        "mean_steps": "Mean steps",
    }
    if metric not in metric_labels:
        raise ValueError(f"unsupported comparison metric: {metric!r}")
    if not summaries:
        raise ValueError("summaries must contain at least one algorithm")
    if width < 200 or height < 150:
        raise ValueError("chart dimensions must be at least 200 by 150")

    values = [getattr(summary, metric) for summary in summaries]
    errors = [
        summary.reward_std_dev if metric == "mean_reward" else 0.0
        for summary in summaries
    ]
    minimum = min(0.0, *(value - error for value, error in zip(values, errors)))
    maximum = max(0.0, *(value + error for value, error in zip(values, errors)))
    if minimum == maximum:
        maximum = minimum + 1.0

    left, right, top, bottom = 72, width - 24, 40, height - 90
    chart_height = bottom - top
    scale_y = lambda value: bottom - (value - minimum) * chart_height / (maximum - minimum)
    bar_width = min(64.0, (right - left) / (len(summaries) * 1.8))
    slot_width = (right - left) / len(summaries)
    zero_y = scale_y(0.0)
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2:.0f}" y="22" text-anchor="middle" font-family="sans-serif" font-size="16">{html.escape(metric_labels[metric])} by algorithm</text>',
        f'<path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="#333"/>',
        f'<path d="M {left} {zero_y:.2f} H {right}" fill="none" stroke="#999" stroke-dasharray="4 3"/>',
    ]

    for index, (summary, value, error) in enumerate(zip(summaries, values, errors)):
        center = left + slot_width * (index + 0.5)
        value_y = scale_y(value)
        bar_y = min(value_y, zero_y)
        bar_height = max(abs(zero_y - value_y), 1.0)
        elements.append(
            f'<rect x="{center - bar_width / 2:.2f}" y="{bar_y:.2f}" width="{bar_width:.2f}" height="{bar_height:.2f}" fill="#1769aa"/>'
        )
        if error:
            error_top, error_bottom = scale_y(value + error), scale_y(value - error)
            elements.append(
                f'<path d="M {center:.2f} {error_top:.2f} V {error_bottom:.2f} M {center - 6:.2f} {error_top:.2f} H {center + 6:.2f} M {center - 6:.2f} {error_bottom:.2f} H {center + 6:.2f}" stroke="#222"/>'
            )
        elements.extend(
            [
                f'<text x="{center:.2f}" y="{bottom + 20}" text-anchor="middle" font-family="sans-serif" font-size="11">{html.escape(summary.algorithm)}</text>',
                f'<text x="{center:.2f}" y="{bar_y - 5:.2f}" text-anchor="middle" font-family="sans-serif" font-size="10">{value:.3g}</text>',
            ]
        )

    elements.extend(
        [
            f'<text x="16" y="{height / 2:.0f}" transform="rotate(-90 16 {height / 2:.0f})" text-anchor="middle" font-family="sans-serif" font-size="12">{html.escape(metric_labels[metric])}</text>',
            "</svg>",
        ]
    )
    Path(path).write_text("\n".join(elements), encoding="utf-8")


def write_comparison_csv(
    path: str | Path, summaries: Sequence[AlgorithmSummary]
) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            ["algorithm", "mean_reward", "reward_std_dev", "success_rate", "mean_steps"]
        )
        for summary in summaries:
            writer.writerow(
                [
                    summary.algorithm,
                    summary.mean_reward,
                    summary.reward_std_dev,
                    summary.success_rate,
                    summary.mean_steps,
                ]
            )


def write_convergence_csv(
    path: str | Path, experiment: TrainingExperiment
) -> None:
    """Write per-episode mean reward and success rate across independent seeds."""
    if not experiment.runs:
        raise ValueError("experiment must contain at least one run")
    episode_count = len(experiment.runs[0].metrics)
    if any(len(run.metrics) != episode_count for run in experiment.runs):
        raise ValueError("all runs must contain the same number of episodes")

    with Path(path).open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["episode", "mean_reward", "success_rate"])
        for index in range(episode_count):
            episode_metrics = [run.metrics[index] for run in experiment.runs]
            writer.writerow(
                [
                    index + 1,
                    fmean(metric.reward for metric in episode_metrics),
                    fmean(float(metric.success) for metric in episode_metrics),
                ]
            )


def write_convergence_svg(
    path: str | Path,
    experiment: TrainingExperiment,
    *,
    width: int = 800,
    height: int = 400,
) -> None:
    """Write a dependency-free SVG chart of mean episode reward across seeds."""
    if width < 200 or height < 150:
        raise ValueError("chart dimensions must be at least 200 by 150")
    if not experiment.runs:
        raise ValueError("experiment must contain at least one run")
    episode_count = len(experiment.runs[0].metrics)
    if episode_count == 0 or any(
        len(run.metrics) != episode_count for run in experiment.runs
    ):
        raise ValueError("all runs must contain the same non-zero number of episodes")

    means = [
        fmean(run.metrics[index].reward for run in experiment.runs)
        for index in range(episode_count)
    ]
    minimum, maximum = min(means), max(means)
    if minimum == maximum:
        minimum -= 1.0
        maximum += 1.0

    left, right, top, bottom = 64, width - 24, 24, height - 48
    points = []
    for index, value in enumerate(means):
        x = left + (right - left) * index / max(episode_count - 1, 1)
        y = bottom - (value - minimum) * (bottom - top) / (maximum - minimum)
        points.append(f"{x:.2f},{y:.2f}")

    title = html.escape(f"Q-learning mean reward across {len(experiment.runs)} seeds")
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2:.0f}" y="18" text-anchor="middle" font-family="sans-serif" font-size="14">{title}</text>',
        f'<path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="#333"/>',
        f'<polyline points="{" ".join(points)}" fill="none" stroke="#1769aa" stroke-width="2"/>',
        f'<text x="{width / 2:.0f}" y="{height - 8}" text-anchor="middle" font-family="sans-serif" font-size="12">Episode</text>',
        f'<text x="14" y="{height / 2:.0f}" transform="rotate(-90 14 {height / 2:.0f})" text-anchor="middle" font-family="sans-serif" font-size="12">Mean reward</text>',
        f'<text x="{left - 8}" y="{bottom + 4}" text-anchor="end" font-family="sans-serif" font-size="10">{minimum:.2f}</text>',
        f'<text x="{left - 8}" y="{top + 4}" text-anchor="end" font-family="sans-serif" font-size="10">{maximum:.2f}</text>',
        "</svg>",
    ]
    Path(path).write_text("\n".join(svg), encoding="utf-8")
