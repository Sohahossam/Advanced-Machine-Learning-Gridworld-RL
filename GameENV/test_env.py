import numpy as np
import rl_env as E


def run(actions):
    """Play a list of actions from the start, return the last (state, reward, done, info)."""
    env = E.CoinMazeEnv()
    env.reset()
    out = None
    for a in actions:
        out = env.step(a)
    return env, out


def test_reset():
    env = E.CoinMazeEnv()
    s = env.reset()
    assert E.decode(s) == (0, 0, 0, 0)
    assert 0 <= s < E.N_STATES


def test_encode_decode():
    for s in range(0, E.N_STATES, 7):
        assert E.encode(*E.decode(s)) == s


def test_border_and_wall_block_move():
    env, (_, r, done, _) = run([E.UP])                    # border above (0,0)
    assert env.state[:2] == (0, 0)
    assert r == E.STEP_PENALTY + E.WALL_PENALTY and not done
    env, (_, r, _, _) = run([E.RIGHT, E.DOWN])            # (0,1) then wall at (1,1)
    assert env.state[:2] == (0, 1)
    assert r == E.STEP_PENALTY + E.WALL_PENALTY


def test_coin_paid_once():
    # walk to coin at (0,4): 4 steps right, then step off and back on
    env, (_, r, _, info) = run([E.RIGHT] * 4)
    assert r == E.STEP_PENALTY + E.COIN_REWARD and info["coins"] == 1
    env.step(E.LEFT)
    _, r, _, info = env.step(E.RIGHT)
    assert r == E.STEP_PENALTY and info["coins"] == 1     # no second payment


def test_collision_landing():
    # phase 0: A at (2,1). phase 1: A at (2,2).
    # agent at (1,2) moves down onto (2,2) just as A arrives there
    _, r, d = E.transition((1, 2, 0, 0), E.DOWN)
    assert d and r == E.COLLISION_PENALTY


def test_collision_swap():
    # agent at (2,2) moves left to (2,1) while A moves (2,1) -> (2,2): they swap cells
    _, r, d = E.transition((2, 2, 0, 0), E.LEFT)
    assert d and r == E.COLLISION_PENALTY


def test_no_collision_when_safe():
    _, r, d = E.transition((2, 0, 0, 0), E.RIGHT)   # agent -> (2,1), A -> (2,2)
    assert not d


def test_goal_is_terminal():
    st = (5, 4, 1, 0)                                     # not terminal? B at (4,4) in phase 1
    assert not E.is_terminal(st)
    ns, r, d = E.transition((4, 5, 0, 0), E.DOWN)
    assert d and r == E.STEP_PENALTY + E.GOAL_REWARD
    # terminal states stay put and pay nothing
    ns2, r2, d2 = E.transition(ns, E.UP)
    assert ns2 == ns and r2 == 0 and d2


def test_timeout():
    env = E.CoinMazeEnv(max_steps=3)
    env.reset()
    for _ in range(3):
        _, _, done, info = env.step(E.UP)                 # keeps bumping the border
    assert done and info["timeout"]


def test_model_matches_step():
    nxt, rew, done = E.build_model()
    env = E.CoinMazeEnv(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = env.reset()
        for _ in range(30):
            a = int(rng.integers(4))
            s2, r, d, info = env.step(a)
            assert s2 == nxt[s, a] and r == rew[s, a]
            if d and not info["timeout"]:
                assert done[s, a]
            if d:
                break
            s = s2


def test_value_iteration_solves_it():
    """Sanity check that the model is valid: plain VI should reach the goal safely."""
    nxt, rew, done = E.build_model()
    gamma, V = 0.97, np.zeros(E.N_STATES)
    for _ in range(500):
        Q = rew + gamma * (~done) * V[nxt]
        V_new = Q.max(axis=1)
        if np.abs(V_new - V).max() < 1e-8:
            break
        V = V_new
    policy = Q.argmax(axis=1)
    env = E.CoinMazeEnv()
    s, total, done_flag = env.reset(), 0.0, False
    while not done_flag:
        s, r, done_flag, info = env.step(policy[s])
        total += r
    assert info["success"] and not info["collision"]
    print(f"VI check: reward {total:.1f}, coins {info['coins']}/{E.N_COINS}, steps {env.steps}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
