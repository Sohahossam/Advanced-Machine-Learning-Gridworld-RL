import numpy as np

from agents.policy_iteration import PolicyIterationAgent, policy_iteration
from agents.value_iteration import ValueIterationAgent, value_iteration
from environment import CoinMazeEnv, N_STATES, build_model, decode, is_terminal


def test_value_iteration_reaches_goal_safely():
    agent = ValueIterationAgent(gamma=0.99, tolerance=1e-8, seed=42)
    agent.train()

    env = CoinMazeEnv()
    state = env.reset()
    done = False
    info = {}
    while not done:
        state, _, done, info = env.step(agent.select_action(state, explore=False))
    assert info["success"] is True
    assert info["collision"] is False


def test_bellman_optimality_holds():
    gamma = 0.97
    v_table, _, _ = value_iteration(gamma=gamma, theta=1e-10)
    nxt, rew, done = build_model()
    q_table = rew + gamma * (~done) * v_table[nxt]
    assert np.abs(v_table - q_table.max(axis=1)).max() < 1e-6


def test_vi_equals_pi():
    v1, _, _ = value_iteration(gamma=0.97, theta=1e-10)
    v2, _, _ = policy_iteration(gamma=0.97, theta=1e-10)
    assert np.allclose(v1, v2, atol=1e-5)

    pi_agent = PolicyIterationAgent(gamma=0.97, tolerance=1e-10, seed=42)
    pi_agent.train()
    assert np.allclose(v1, pi_agent.v_table, atol=1e-5)


def test_terminal_states_have_zero_value():
    v_table, _, _ = value_iteration(gamma=0.99, theta=1e-8)
    for s in range(N_STATES):
        if is_terminal(decode(s)):
            assert v_table[s] == 0.0
