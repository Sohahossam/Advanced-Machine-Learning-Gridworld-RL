# Advanced-Machine-Learning-Gridworld-RL
AIE322 Advanced Machine Learning project comparing Value Iteration, Q-learning, and REINFORCE in a Python Gridworld game.

## Member 3: Q-learning

The `q_learning` package implements tabular Q-learning, multi-seed episode
training, hyperparameter trials, and dependency-free convergence/comparison
reports. It uses observations directly as Q-table keys; dynamic obstacle
positions and movement phases must therefore be part of each hashable
observation to satisfy the Markov property.

The training API accepts an environment factory and a sequence of discrete
actions. The environment's `reset()` may return an observation or the
Gymnasium-style `(observation, info)` pair. `step(action)` may return either
the Gymnasium five-tuple or the older four-tuple. For reproducible runs,
`reset(seed=...)` is used when the environment supports it. A terminated
transition does not bootstrap; a truncated transition does.

```python
from q_learning import train_across_seeds, write_convergence_csv, write_convergence_svg

experiment = train_across_seeds(
    env_factory=GridworldEnv,
    actions=("up", "right", "down", "left"),
    episodes=500,
    seeds=(7, 21, 42),
    max_steps=200,
    agent_parameters={
        "learning_rate": 0.1,
        "discount_factor": 0.99,
        "epsilon": 1.0,
        "epsilon_decay": 0.995,
        "min_epsilon": 0.02,
    },
)
write_convergence_csv("q_learning_curve.csv", experiment)
write_convergence_svg("q_learning_curve.svg", experiment)
```

`run_hyperparameter_search()` runs each supplied parameter configuration over
the same seeds. `compare_algorithms()` accepts a `TrainingExperiment` or episode metrics from
Q-learning and other agents, then `write_comparison_csv()` exports mean reward,
population standard deviation, success rate, and mean episode length.
`write_comparison_svg()` plots mean reward (with standard-deviation bars),
success rate, or mean episode length. This makes the
comparison reusable when the other team agents and common evaluation setup are
available.

Run the focused tests with:

```powershell
python -m unittest discover -s tests -v
```
