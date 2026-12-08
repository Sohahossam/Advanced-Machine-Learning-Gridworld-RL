import csv
import tempfile
import unittest
from pathlib import Path

from q_learning import (
    EpisodeMetrics,
    QLearningAgent,
    compare_algorithms,
    train_across_seeds,
    write_comparison_csv,
    write_comparison_svg,
    write_convergence_csv,
    write_convergence_svg,
)


class OneStepEnv:
    def reset(self, seed=None):
        self.seed = seed
        return "start", {}

    def step(self, action):
        return "goal", 2.0, True, False, {"success": True}


class LegacyOneStepEnv:
    def reset(self):
        return "start"

    def step(self, action):
        return "goal", 2.0, True, {"success": True}


class QLearningTests(unittest.TestCase):
    def test_update_uses_bellman_target_and_skips_terminal_bootstrap(self):
        agent = QLearningAgent(("left", "right"), learning_rate=0.5, discount_factor=0.9)
        agent.q_table["next"] = {"left": 4.0, "right": 1.0}

        updated = agent.update(
            "state", "left", 2.0, "next", terminated=False
        )
        self.assertEqual(updated, 2.8)
        terminal_value = agent.update(
            "state", "right", 2.0, "next", terminated=True
        )
        self.assertEqual(terminal_value, 1.0)

    def test_epsilon_decay_respects_minimum(self):
        agent = QLearningAgent(
            ("left",), epsilon=0.2, epsilon_decay=0.5, min_epsilon=0.1
        )
        agent.decay_exploration()
        agent.decay_exploration()
        self.assertEqual(agent.epsilon, 0.1)

    def test_training_supports_gymnasium_and_legacy_env_signatures(self):
        experiment = train_across_seeds(
            OneStepEnv,
            ("stay",),
            episodes=2,
            seeds=(3, 5),
            max_steps=4,
        )
        self.assertEqual(len(experiment.runs), 2)
        self.assertEqual(experiment.runs[0].metrics[0].reward, 2.0)
        self.assertTrue(experiment.runs[0].metrics[0].success)

        legacy = train_across_seeds(
            LegacyOneStepEnv,
            ("stay",),
            episodes=1,
            seeds=(3,),
            max_steps=4,
        )
        self.assertEqual(legacy.runs[0].metrics[0].steps, 1)

    def test_reports_write_convergence_and_comparison_artifacts(self):
        experiment = train_across_seeds(
            OneStepEnv,
            ("stay",),
            episodes=2,
            seeds=(3, 5),
            max_steps=4,
        )
        metrics = [
            EpisodeMetrics(1, 1.0, 3, True),
            EpisodeMetrics(2, -1.0, 5, False),
        ]
        summary = compare_algorithms({"Q-learning": metrics})[0]
        self.assertEqual(summary.mean_reward, 0.0)
        self.assertEqual(summary.reward_std_dev, 1.0)
        self.assertEqual(summary.success_rate, 0.5)

        with tempfile.TemporaryDirectory() as directory:
            convergence_csv = Path(directory) / "curve.csv"
            comparison_csv = Path(directory) / "comparison.csv"
            convergence_svg = Path(directory) / "curve.svg"
            comparison_svg = Path(directory) / "comparison.svg"
            write_convergence_csv(convergence_csv, experiment)
            write_comparison_csv(comparison_csv, [summary])
            write_comparison_svg(comparison_svg, [summary])
            write_convergence_svg(convergence_svg, experiment)

            with convergence_csv.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertEqual(float(rows[0]["mean_reward"]), 2.0)
            self.assertIn("<svg", convergence_svg.read_text(encoding="utf-8"))
            self.assertIn("<svg", comparison_svg.read_text(encoding="utf-8"))
            with comparison_csv.open(newline="", encoding="utf-8") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 1)

    def test_comparison_accepts_seed_aggregated_experiment(self):
        experiment = train_across_seeds(
            OneStepEnv,
            ("stay",),
            episodes=1,
            seeds=(3, 5),
            max_steps=4,
        )
        summary = compare_algorithms({"Q-learning": experiment})[0]
        self.assertEqual(summary.mean_reward, 2.0)
        self.assertEqual(summary.success_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
