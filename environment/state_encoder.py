"""State encoding and feature extraction for the 6x6 Coin Maze environment."""

from __future__ import annotations

from math import lcm
import numpy as np

N: int = 6
COINS: list[tuple[int, int]] = [(0, 4), (3, 0), (5, 2)]
N_COINS: int = len(COINS)
COIN_BIT: dict[tuple[int, int], int] = {pos: i for i, pos in enumerate(COINS)}
MASKS: int = 1 << N_COINS  # 8

PATROLS: list[list[tuple[int, int]]] = [
    [(2, 1), (2, 2), (2, 3)],  # Obstacle A: left <-> right on row 2
    [(3, 4), (4, 4), (5, 4)],  # Obstacle B: up <-> down on column 4
]

PHASES: int = lcm(*[2 * (len(p) - 1) for p in PATROLS])  # 4
N_STATES: int = N * N * PHASES * MASKS  # 6 * 6 * 4 * 8 = 1152


def encode(r: int, c: int, phase: int, mask: int) -> int:
    """Encode (row, col, phase, coin_mask) into a unique integer in [0, 1152)."""
    if not (0 <= r < N and 0 <= c < N):
        raise ValueError(f"Position ({r}, {c}) out of bounds for {N}x{N} grid")
    if not (0 <= phase < PHASES):
        raise ValueError(f"Phase {phase} out of bounds [0, {PHASES})")
    if not (0 <= mask < MASKS):
        raise ValueError(f"Coin mask {mask} out of bounds [0, {MASKS})")
    return ((r * N + c) * PHASES + phase) * MASKS + mask


def decode(idx: int) -> tuple[int, int, int, int]:
    """Decode an integer state index in [0, 1152) into (row, col, phase, mask)."""
    if not (0 <= idx < N_STATES):
        raise ValueError(f"State index {idx} out of bounds [0, {N_STATES})")
    mask = idx % MASKS
    idx //= MASKS
    phase = idx % PHASES
    idx //= PHASES
    return idx // N, idx % N, phase, mask


def state_to_features(state: tuple[int, int, int, int]) -> np.ndarray:
    """Convert (row, col, phase, mask) into a normalized float32 feature vector.

    Features (length 9):
        - [row / (N - 1), col / (N - 1)]
        - one-hot phase (length PHASES = 4)
        - coin collected flags (length N_COINS = 3)
    """
    r, c, phase, mask = state
    features: list[float] = [r / (N - 1), c / (N - 1)]
    features.extend(1.0 if phase == p else 0.0 for p in range(PHASES))
    features.extend(float((mask >> i) & 1) for i in range(N_COINS))
    return np.array(features, dtype=np.float32)


FEATURE_DIM: int = 2 + PHASES + N_COINS
