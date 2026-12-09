# Experimental Protocol

## 1. Strict Seed Separation (Zero Leakage)
Seeds in `configs/seeds.json` are partitioned into three disjoint sets:
- **Validation Seeds**: `[11, 22, 33]` (`validation_episodes = 100`, eval seeds `1000..3999`) — used exclusively by `python -m experiments.validate` to tune hyperparameters (`learning_rate`, `epsilon_decay`, `tolerance`, `entropy_coef`).
- **Training Seeds**: `[42, 123, 256, 512, 1024]` — used by `python -m experiments.train_all` to train 5 independent models per algorithm (15 models total).
- **Held-Out Evaluation Seeds**: starting at `10000` (`400` episodes per policy × `15` policies = `6,000` episodes) — used exclusively by `python -m experiments.evaluate` on `configs/original.json` with `explore=False` (frozen policies).
- **Robustness Evaluation Seeds**: starting at `20000` (`200` episodes per policy × `15` policies × `3` unseen variants = `9,000` episodes) — used by `python -m experiments.robustness`.

## 2. Frozen Evaluation Policy Rules
During evaluation and robustness testing:
- Exploration is disabled (`explore=False`).
- No Q-table, policy parameter $\theta$, or value baseline updates occur.
- Timestep limit is `max_steps = 100`.

## 3. Metrics Reported
- **Success Rate**: fraction of episodes reaching goal `(5, 5)`.
- **Mean Episode Reward & Standard Deviation**: episode-level and between-seed standard deviation across the 5 independent seeds.
- **Collision Rate** and **Timeout Rate**.
- **Mean Episode Steps** and **Mean Coins Collected** (`0..3`).
- **Mean Training / Planning Time** (seconds).

## 4. Robustness Generalization Suite
1. `unseen_starts.json`: Tests generalization to arbitrary non-terminal starting states and obstacle phases unseen during fixed-start training.
2. `stochastic.json`: Tests robustness under 20% action-slip dynamics.
3. `modified_rewards.json`: Tests sensitivity to reduced coin incentives (`coin_reward = 2.0`).

## 5. Failure Case Analysis
`python -m experiments.failure_analysis` scans `evaluation_raw.csv` and `robustness_raw.csv` for real failed episodes (`success == False`), deterministically replays each episode from its exact `eval_seed` and saved `.npz` policy, and stores full step-by-step trajectories in `results/failure_cases/`.
