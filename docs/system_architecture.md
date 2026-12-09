# System Architecture

## 1. Layered Repository Architecture
```
Advanced-Machine-Learning-Gridworld-RL/
├── environment/        # Shared MDP dynamics, state encoding, reward config, CoinMazeEnv
├── agents/             # BaseAgent interface, Value Iteration, Policy Iteration, REINFORCE, Policy Loader
├── q_learning/         # Preserved & extended tabular Q-learning package (save/load, metrics, reporting)
├── configs/            # JSON definitions for environments, hyperparameters, and disjoint seeds
├── experiments/        # Validation, multi-seed training, held-out eval, robustness, plots, failure analysis
├── visualization/      # Pygame GUI, sprite renderer, policy/value overlays, comparison dashboard
├── models/             # 15 persisted .npz policies (3 algorithms x 5 seeds)
├── results/            # Raw CSVs, aggregated summaries, 10 PNG figures, failure case JSON/CSVs
├── tests/              # Automated pytest unit & integration test suite
└── notebooks/          # Reproducible Jupyter notebooks for VI, Q-learning, REINFORCE, and final comparison
```

## 2. Unified Agent Interface (`agents/base_agent.py`)
All agents expose a common contract for training, inference, inspection, and serialization:
- `select_action(state: int, *, explore: bool = False) -> int`
- `action_probabilities(state: int) -> np.ndarray`
- `state_value(state: int) -> float`
- `save(path)` / `load(path)` using portable `.npz` archives (`allow_pickle=False`) with JSON metadata.
- `agents/policy_loader.py` inspects the `"algorithm"` tag inside any `.npz` file and instantiates the matching agent class automatically for evaluation, failure reproduction, and GUI visualization.

## 3. Algorithm Implementations
1. **Value Iteration (`agents/value_iteration.py`)**: Exact Bellman optimality solver over the 1,152-state deterministic MDP transition model (`build_model()`).
2. **Policy Iteration (`agents/policy_iteration.py`)**: Additional DP baseline alternating iterative policy evaluation and greedy policy improvement.
3. **Tabular Q-learning (`q_learning/agent.py`)**: Epsilon-greedy off-policy TD(0) learning over hashable integer states, with proper separation of `terminated` (no bootstrap) vs `truncated` timeouts (bootstraps).
4. **REINFORCE (`agents/reinforce.py`)**: From-scratch Monte Carlo policy gradient with numerically stable softmax, discounted returns $G_t$, a learned per-state value baseline $V(s)$, and entropy regularization.

## 4. Reproducibility & CI Pipeline
- All randomness is explicitly seeded via `configs/seeds.json`.
- `.github/workflows/tests.yml` executes `python -m pytest tests/ -v` on every push and pull request.
