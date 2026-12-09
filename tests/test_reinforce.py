import numpy as np

from agents.reinforce import (
    REINFORCEAgent,
    compute_discounted_returns,
    stable_softmax,
)


def test_stable_softmax_handles_extreme_logits():
    logits = np.array([1000.0, 1001.0, 999.0, -1000.0])
    probs = stable_softmax(logits)
    assert np.all(np.isfinite(probs))
    assert np.isclose(np.sum(probs), 1.0)
    assert np.argmax(probs) == 1


def test_discounted_returns():
    returns = compute_discounted_returns([1.0, 2.0, 4.0], gamma=0.5)
    assert np.allclose(returns, np.array([3.0, 4.0, 4.0]))


def test_reinforce_update_increases_positive_action_prob():
    agent = REINFORCEAgent(
        n_states=4,
        n_actions=4,
        learning_rate=0.1,
        gamma=0.99,
        use_baseline=False,
        entropy_coef=0.0,
        seed=42,
    )
    before = agent.action_probabilities(0)[2]
    agent.update_episode([0], [2], [10.0])
    after = agent.action_probabilities(0)[2]
    assert after > before


def test_reinforce_learns_trivial_bandit_env():
    class BanditEnv:
        def reset(self, seed=None):
            return 0

        def step(self, action):
            reward = 5.0 if action == 1 else -5.0
            return 0, reward, True, {"success": action == 1, "collision": False, "timeout": False, "coins": 0}

    agent = REINFORCEAgent(
        n_states=2,
        n_actions=4,
        learning_rate=0.05,
        gamma=0.99,
        use_baseline=True,
        entropy_coef=0.0,
        seed=7,
    )
    agent.train(BanditEnv, episodes=150, max_steps=1)
    assert agent.select_action(0, explore=False) == 1
