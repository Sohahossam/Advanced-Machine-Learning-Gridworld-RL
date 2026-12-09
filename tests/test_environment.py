import numpy as np
import pytest

from environment import (
    COIN_REWARD,
    COLLISION_PENALTY,
    CoinMazeEnv,
    DOWN,
    GOAL_REWARD,
    LEFT,
    N_STATES,
    RIGHT,
    STEP_PENALTY,
    UP,
    WALL_PENALTY,
    build_model,
    decode,
    is_terminal,
    transition,
)


def _run_actions(actions):
    env = CoinMazeEnv()
    env.reset()
    out = None
    for action in actions:
        out = env.step(action)
    return env, out


def test_reset_starts_at_origin():
    env = CoinMazeEnv()
    state = env.reset()
    assert decode(state) == (0, 0, 0, 0)
    assert 0 <= state < N_STATES


def test_border_and_wall_block_move():
    env, (_, reward, done, _) = _run_actions([UP])
    assert env.state[:2] == (0, 0)
    assert reward == STEP_PENALTY + WALL_PENALTY
    assert not done

    env, (_, reward, _, _) = _run_actions([RIGHT, DOWN])
    assert env.state[:2] == (0, 1)
    assert reward == STEP_PENALTY + WALL_PENALTY


def test_coin_paid_once():
    env, (_, reward, _, info) = _run_actions([RIGHT] * 4)
    assert reward == STEP_PENALTY + COIN_REWARD
    assert info["coins"] == 1

    env.step(LEFT)
    _, reward, _, info = env.step(RIGHT)
    assert reward == STEP_PENALTY
    assert info["coins"] == 1


def test_collision_landing_and_swap():
    _, reward, done = transition((1, 2, 0, 0), DOWN)
    assert done and reward == COLLISION_PENALTY

    _, reward, done = transition((2, 2, 0, 0), LEFT)
    assert done and reward == COLLISION_PENALTY

    # Verify swap collision sets info["collision"] = True in CoinMazeEnv
    env = CoinMazeEnv()
    env.reset()
    env.state = (2, 2, 0, 0)
    _, reward, done, info = env.step(LEFT)
    assert done and reward == COLLISION_PENALTY
    assert info["collision"] is True
    assert info["success"] is False


def test_no_collision_when_safe():
    _, _, done = transition((2, 0, 0, 0), RIGHT)
    assert not done


def test_goal_is_terminal():
    assert not is_terminal((5, 4, 1, 0))
    ns, reward, done = transition((4, 5, 0, 0), DOWN)
    assert done and reward == STEP_PENALTY + GOAL_REWARD

    ns2, reward2, done2 = transition(ns, UP)
    assert ns2 == ns and reward2 == 0.0 and done2


def test_timeout_sets_truncated_flag():
    env = CoinMazeEnv(max_steps=3)
    env.reset()
    for _ in range(3):
        _, _, done, info = env.step(UP)
    assert done
    assert info["timeout"] is True
    assert info["truncated"] is True
    assert info["terminated"] is False


def test_build_model_matches_env_step():
    nxt, rew, done = build_model()
    env = CoinMazeEnv(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = env.reset()
        for _ in range(30):
            a = int(rng.integers(4))
            s2, r, d, info = env.step(a)
            assert s2 == nxt[s, a]
            assert r == rew[s, a]
            if d and not info["timeout"]:
                assert done[s, a]
            if d:
                break
            s = s2


def test_step_requires_reset_and_valid_action():
    env = CoinMazeEnv()
    with pytest.raises(RuntimeError):
        env.step(UP)
    env.reset()
    with pytest.raises(ValueError):
        env.step(99)
