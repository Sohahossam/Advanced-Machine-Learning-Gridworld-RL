# Advanced-Machine-Learning-Gridworld-RL

AIE322 Advanced Machine Learning project comparing **Value Iteration** (Dynamic Programming), **Tabular Q-learning** (Value-Based TD RL), and **REINFORCE** (Monte Carlo Policy Gradient) on a shared **6×6 Coin Maze** gridworld environment with moving patrol obstacles, static walls, collectible coins, and robustness generalization variants.

## Project Structure

```
Advanced-Machine-Learning-Gridworld-RL/
├── environment/          # Shared 6x6 CoinMazeEnv, 1,152-state encoder, transition model, rewards
├── agents/               # BaseAgent interface, ValueIterationAgent, PolicyIterationAgent, REINFORCEAgent, policy_loader
├── q_learning/           # Preserved & extended Q-learning package (save/load, metrics, between-seed reporting)
├── configs/              # JSON environment variants, validated hyperparameters, disjoint seeds
├── experiments/          # Validation, multi-seed training, evaluation, robustness, plots, failure analysis
├── visualization/        # Interactive Pygame GUI, sprite renderer, policy/value heatmaps, dashboard
├── models/               # 15 saved .npz policies (3 algorithms x 5 seeds)
├── results/              # Training/evaluation CSVs, 10 PNG figures, reproduced failure cases
├── tests/                # Pytest unit & integration tests (33 tests)
├── notebooks/            # Executed Jupyter analysis notebooks
├── docs/                 # Design docs, contribution log, final_report.pdf, presentation.pptx
├── assets/               # Sprites (robot, enemy, coin, goal) & GUI screenshots
├── main.py               # Entry point for Pygame GUI
├── requirements.txt      # Pinned tested package versions
└── .github/workflows/    # GitHub Actions CI test workflow
```

## Quickstart & Reproducibility

```bash
# Install dependencies
pip install -r requirements.txt

# Run automated tests
python -m pytest tests/ -v

# Validate hyperparameters (independent validation seeds)
python -m experiments.validate --episodes 4000

# Train all agents across 5 seeds (generates 15 saved policies in models/)
python -m experiments.train_all

# Evaluate frozen policies on 6,000 held-out episodes (original environment)
python -m experiments.evaluate

# Run robustness bonus experiments (9,000 episodes across 3 unseen variants)
python -m experiments.robustness

# Generate all 10 experimental figures
python -m experiments.generate_plots

# Identify and reproduce observed failure cases
python -m experiments.failure_analysis

# Launch the interactive Pygame GUI
python main.py
```

## Experimental Results Summary

### 1. Original Environment (6,000 Held-Out Episodes: 400 episodes × 5 seeds × 3 algorithms)

| Algorithm | Success Rate | Mean Reward (± Between-Seed Std) | Mean Steps | Mean Coins | Mean Train Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Value Iteration** | 100.0% | 60.00 ± 0.00 | 10.00 | 2.00 | 0.0019 |
| **Q-learning** | 100.0% | 60.00 ± 0.00 | 10.00 | 2.00 | 3.66 |
| **REINFORCE** | 100.0% | 56.00 ± 4.90 | 10.00 | 1.60 | 22.80 |

### 2. Robustness Generalization Suite (9,000 Unseen-Variant Episodes)

| Variant | Value Iteration | Q-learning | REINFORCE |
| --- | --- | --- | --- |
| **Unseen Starts** | **100.0%** (61.32) | 70.0% (-4.41) | 71.2% (1.44) |
| **Stochastic (20% Slip)** | 86.7% (39.27) | **87.8%** (39.82) | 86.7% (34.98) |
| **Modified Rewards (`coin=2.0`)** | 100.0% (44.00) | 100.0% (44.00) | 100.0% (43.20) |

## Key Findings & Failure Analysis

1. **Exact Global Planning vs. On-Trajectory Learning**: Value Iteration solves all 1,152 Markov states in 22 iterations (~2 ms), achieving 100% success even from unseen starting positions. Tabular Q-learning and REINFORCE match optimal reward on the original fixed-start task, but degrade on `unseen_starts` (`70.0%` and `71.2%`) when initialized in states rarely visited during fixed-start training (leading to obstacle collisions or looping timeouts, saved in `results/failure_cases/`).
2. **Sensitivity to Stochastic Slip**: Under 20% action-slip noise, deterministic policies trained on the deterministic MDP drop to ~87% success because optimal paths pass adjacent to moving patrol corridors.
3. **Preserved `q_learning` Package**: The original `q_learning` API (`train_across_seeds`, `run_hyperparameter_search`, `compare_algorithms`, CSV/SVG exports) is preserved and extended with `.npz` persistence, frozen evaluation, truncation vs. termination handling, and between-seed convergence bands.

<!-- final-verification:start -->
## Final verification and reproducibility

Run the additional audit on the existing held-out episode records:

```bash
python -m pytest tests/ -v
python -m experiments.final_audit
python -m experiments.final_evidence
```

See [final verification instructions](FINAL_ADDON_README.md) and the generated
[results addendum](docs/final_results_addendum.md) after executing these commands.
The additional audit reports means and sample standard deviations across independent
training seeds, paired robustness changes in return and success percentage points,
and coverage of each method, seed and condition. It does not itself establish
held-out independence or in-memory policy immutability.

Value Iteration uses a known transition model, unlike the two model-free methods.
Timing comparisons must identify whether model construction and policy extraction
are included. A changed reward schedule alters the numerical return scale and is
not by itself evidence of degraded navigation.
<!-- final-verification:end -->
