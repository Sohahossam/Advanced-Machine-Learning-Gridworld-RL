"""Policy heatmap and action-probability visualization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agents.base_agent import BaseAgent
from environment.state_encoder import N, encode
from environment.transition_model import ACTION_NAMES, GOAL, WALLS

ARROWS = {0: "↑", 1: "↓", 2: "←", 3: "→"}


def extract_grid_values_and_policy(
    agent: BaseAgent,
    *,
    phase: int = 0,
    mask: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (values_6x6, policy_6x6) for a fixed obstacle phase and coin mask."""
    values = np.full((N, N), np.nan, dtype=np.float64)
    policy = np.full((N, N), -1, dtype=np.int64)
    for r in range(N):
        for c in range(N):
            if (r, c) in WALLS:
                continue
            s = encode(r, c, phase, mask)
            values[r, c] = float(agent.state_value(s))
            policy[r, c] = int(agent.select_action(s, explore=False))
    return values, policy


def value_to_rgb(value: float, vmin: float, vmax: float) -> tuple[int, int, int]:
    """Map a scalar state value to a clean teal-gold RGB tint for Pygame overlays."""
    if not np.isfinite(value) or vmax <= vmin:
        return (40, 52, 68)
    t = float(np.clip((value - vmin) / (vmax - vmin), 0.0, 1.0))
    r = int(30 + 180 * t)
    g = int(60 + 135 * t)
    b = int(120 - 70 * t)
    return (r, g, b)


def save_policy_heatmap(
    agent: BaseAgent,
    out_path: str | Path,
    *,
    phase: int = 0,
    mask: int = 0,
    title: str = "State Values & Greedy Policy",
) -> None:
    """Save a Matplotlib heatmap of V(s) with greedy directional policy arrows."""
    values, policy = extract_grid_values_and_policy(agent, phase=phase, mask=mask)
    fig, ax = plt.subplots(figsize=(6, 5.4))
    im = ax.imshow(values, cmap="viridis")
    plt.colorbar(im, ax=ax, label="V(s)")

    for r in range(N):
        for c in range(N):
            if (r, c) in WALLS:
                ax.text(c, r, "#", ha="center", va="center", color="white", weight="bold", fontsize=14)
            elif (r, c) == GOAL:
                ax.text(c, r, "G", ha="center", va="center", color="white", weight="bold", fontsize=14)
            else:
                act = int(policy[r, c])
                ax.text(c, r, ARROWS[act], ha="center", va="center", color="white", fontsize=15)

    ax.set_title(f"{title} (phase={phase}, mask={mask:03b})")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def format_action_probabilities(agent: Any, state_idx: int) -> list[tuple[str, float]]:
    """Return [(action_name, probability)] for HUD inspection."""
    probs = np.asarray(agent.action_probabilities(state_idx), dtype=np.float64)
    return [(ACTION_NAMES[i], float(probs[i])) for i in range(len(ACTION_NAMES))]
