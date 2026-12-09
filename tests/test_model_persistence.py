import numpy as np

from agents.policy_iteration import PolicyIterationAgent
from agents.policy_loader import discover_models, load_policy
from agents.reinforce import REINFORCEAgent
from agents.value_iteration import ValueIterationAgent
from q_learning.agent import QLearningAgent


def test_all_agents_save_and_load_roundtrip(tmp_path):
    vi = ValueIterationAgent(gamma=0.99, tolerance=1e-6, seed=42)
    vi.train()
    vi_path = tmp_path / "value_iteration" / "seed_42.npz"
    vi.save(vi_path)
    vi_loaded = load_policy(vi_path)
    assert isinstance(vi_loaded, ValueIterationAgent)
    assert np.array_equal(vi.policy, vi_loaded.policy)
    assert np.allclose(vi.v_table, vi_loaded.v_table)

    pi = PolicyIterationAgent(gamma=0.99, tolerance=1e-6, seed=42)
    pi.train()
    pi_path = tmp_path / "policy_iteration" / "seed_42.npz"
    pi.save(pi_path)
    pi_loaded = load_policy(pi_path)
    assert isinstance(pi_loaded, PolicyIterationAgent)
    assert np.array_equal(pi.policy, pi_loaded.policy)

    ql = QLearningAgent((0, 1, 2, 3), seed=42)
    ql.q_table[0] = {0: -1.0, 1: 5.0, 2: 0.0, 3: 2.0}
    ql_path = tmp_path / "q_learning" / "seed_42.npz"
    ql.save(ql_path)
    ql_loaded = load_policy(ql_path)
    assert isinstance(ql_loaded, QLearningAgent)
    assert ql_loaded.select_action(0, explore=False) == 1
    assert ql_loaded.q_value(0, 3) == 2.0

    rf = REINFORCEAgent(seed=42)
    rf.theta[0] = np.array([0.0, 0.1, 3.0, 0.2])
    rf.baseline[0] = 12.5
    rf_path = tmp_path / "reinforce" / "seed_42.npz"
    rf.save(rf_path)
    rf_loaded = load_policy(rf_path)
    assert isinstance(rf_loaded, REINFORCEAgent)
    assert rf_loaded.select_action(0, explore=False) == 2
    assert rf_loaded.state_value(0) == 12.5

    found = discover_models(tmp_path)
    assert set(found.keys()) == {"value_iteration", "q_learning", "reinforce"}
    assert list(found["value_iteration"].keys()) == [42]
