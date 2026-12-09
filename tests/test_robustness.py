from environment import CoinMazeEnv, decode
from experiments.metrics import CONFIGS_DIR


def test_unseen_starts_excludes_original_start_and_is_valid():
    env = CoinMazeEnv.from_config(CONFIGS_DIR / "unseen_starts.json", seed=123)
    starts = set()
    for i in range(60):
        s = env.reset(seed=500 + i)
        st = decode(s)
        assert st != (0, 0, 0, 0)
        assert st[3] == 0
        starts.add(st[:2])
    assert len(starts) > 5


def test_stochastic_env_produces_action_slips():
    env = CoinMazeEnv.from_config(CONFIGS_DIR / "stochastic.json", seed=99)
    slips = 0
    trials = 200
    for i in range(trials):
        env.reset(seed=i)
        _, _, _, info = env.step(3)
        if info["slipped"]:
            slips += 1
    rate = slips / trials
    assert 0.08 < rate < 0.35


def test_modified_rewards_reduces_coin_reward():
    env_orig = CoinMazeEnv.from_config(CONFIGS_DIR / "original.json")
    env_mod = CoinMazeEnv.from_config(CONFIGS_DIR / "modified_rewards.json")
    assert env_mod.reward_config.coin_reward < env_orig.reward_config.coin_reward

    env_mod.reset()
    total_r = 0.0
    for _ in range(4):
        _, r, _, info = env_mod.step(3)  # move right to coin at (0, 4)
        total_r = r
    assert info["coins"] == 1
    assert total_r == env_mod.reward_config.step_penalty + env_mod.reward_config.coin_reward
