"""Transition rules, obstacle schedules, collision detection, and MDP model builder."""

from __future__ import annotations

import numpy as np

from .rewards import RewardConfig, compute_reward
from .state_encoder import (
    COIN_BIT,
    N,
    N_STATES,
    PATROLS,
    PHASES,
    decode,
    encode,
)

START: tuple[int, int] = (0, 0)
GOAL: tuple[int, int] = (5, 5)
WALLS: set[tuple[int, int]] = {(1, 1), (3, 3), (4, 1)}

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
N_ACTIONS: int = 4
ACTION_NAMES: list[str] = ["UP", "DOWN", "LEFT", "RIGHT"]
MOVES: dict[int, tuple[int, int]] = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
}


def _patrol_pos(path: list[tuple[int, int]], t: int) -> tuple[int, int]:
    """Return an obstacle's position at time t (ping-pong along its path)."""
    period = 2 * (len(path) - 1)
    i = t % period
    if i >= len(path):
        i = period - i
    return path[i]


OBS_AT: list[tuple[tuple[int, int], ...]] = [
    tuple(_patrol_pos(p, t) for p in PATROLS) for t in range(PHASES)
]


def is_terminal(state: tuple[int, int, int, int]) -> bool:
    """Return True if the agent is on the goal or on an obstacle at this phase."""
    r, c, phase, _ = state
    return (r, c) == GOAL or (r, c) in OBS_AT[phase]


def check_collision(
    r: int,
    c: int,
    nr: int,
    nc: int,
    phase: int,
    new_phase: int,
) -> bool:
    """Detect landing collision or head-on cell swap with a moving obstacle."""
    old_obs, new_obs = OBS_AT[phase], OBS_AT[new_phase]
    if (nr, nc) in new_obs:
        return True
    for i in range(len(PATROLS)):
        if old_obs[i] == (nr, nc) and new_obs[i] == (r, c):
            return True
    return False


def transition(
    state: tuple[int, int, int, int],
    action: int,
    reward_config: RewardConfig | None = None,
) -> tuple[tuple[int, int, int, int], float, bool]:
    """Return (next_state, reward, done) for taking `action` in `state`."""
    if is_terminal(state):
        return state, 0.0, True

    if action not in MOVES:
        raise ValueError(f"Invalid action {action!r}; expected one of {tuple(MOVES)}")

    r, c, phase, mask = state
    dr, dc = MOVES[action]
    nr, nc = r + dr, c + dc

    hit_wall = not (0 <= nr < N and 0 <= nc < N) or (nr, nc) in WALLS
    if hit_wall:
        nr, nc = r, c

    new_phase = (phase + 1) % PHASES
    if check_collision(r, c, nr, nc, phase, new_phase):
        reward = compute_reward(hit_obstacle=True, config=reward_config)
        return (nr, nc, new_phase, mask), reward, True

    collected_coin = False
    if (nr, nc) in COIN_BIT and not (mask >> COIN_BIT[(nr, nc)]) & 1:
        mask |= 1 << COIN_BIT[(nr, nc)]
        collected_coin = True

    reached_goal = (nr, nc) == GOAL
    reward = compute_reward(
        hit_wall=hit_wall,
        collected_coin=collected_coin,
        reached_goal=reached_goal,
        config=reward_config,
    )
    return (nr, nc, new_phase, mask), reward, reached_goal


def get_action_distribution(
    action: int, slip_prob: float = 0.0
) -> list[tuple[int, float]]:
    """Return [(executed_action, probability)] under optional uniform slip."""
    if not (0.0 <= slip_prob <= 1.0):
        raise ValueError(f"slip_prob must be in [0, 1], got {slip_prob}")
    if slip_prob == 0.0:
        return [(action, 1.0)]
    other_prob = slip_prob / (N_ACTIONS - 1)
    return [
        (a, 1.0 - slip_prob if a == action else other_prob)
        for a in range(N_ACTIONS)
    ]


def build_model(
    reward_config: RewardConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic MDP arrays (next_state, reward, done) of shape (1152, 4)."""
    nxt = np.zeros((N_STATES, N_ACTIONS), dtype=np.int64)
    rew = np.zeros((N_STATES, N_ACTIONS), dtype=np.float64)
    done = np.zeros((N_STATES, N_ACTIONS), dtype=bool)
    for s in range(N_STATES):
        st = decode(s)
        for a in range(N_ACTIONS):
            ns, r, d = transition(st, a, reward_config=reward_config)
            nxt[s, a] = encode(*ns)
            rew[s, a] = r
            done[s, a] = d
    return nxt, rew, done
