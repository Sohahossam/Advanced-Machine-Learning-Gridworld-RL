import pandas as pd

from agents.value_iteration import ValueIterationAgent
from environment import CoinMazeEnv
from experiments.evaluate import evaluate_models_on_env
from experiments.metrics import CONFIGS_DIR, summarize_by_algorithm, summarize_episode_records, EpisodeRecord


def test_summarize_episode_records():
    records = [
        EpisodeRecord("value_iteration", 42, 1, 60.0, 10, True, 2, False, False),
        EpisodeRecord("value_iteration", 42, 2, -50.0, 5, False, 0, True, False),
    ]
    stats = summarize_episode_records(records)
    assert stats["episodes"] == 2.0
    assert stats["mean_reward"] == 5.0
    assert stats["success_rate"] == 0.5
    assert stats["collision_rate"] == 0.5
    assert stats["mean_coins"] == 1.0


def test_evaluate_models_on_env_with_saved_policy(tmp_path):
    model_dir = tmp_path / "models"
    vi = ValueIterationAgent(gamma=0.99, tolerance=1e-6, seed=42)
    vi.train(CoinMazeEnv.from_config(CONFIGS_DIR / "original.json").reward_config)
    vi.save(model_dir / "value_iteration" / "seed_42.npz")

    raw_df = evaluate_models_on_env(
        env_config_path=CONFIGS_DIR / "original.json",
        env_name="original",
        episodes_per_policy=10,
        seed_start=9000,
        models_dir=model_dir,
    )
    assert len(raw_df) == 10
    assert raw_df["success"].all()
    assert raw_df["eval_seed"].is_unique

    summary = summarize_by_algorithm(raw_df)
    assert float(summary.iloc[0]["success_rate"]) == 1.0
    assert isinstance(summary, pd.DataFrame)
