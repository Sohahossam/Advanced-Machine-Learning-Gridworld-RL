# Coin Maze RL — final experimental addendum

Audited episode records: **15,000**. Method/condition/seed groups: **60**.
Training seeds: 42, 123, 256, 512, 1024.

Mean and sample SD are calculated across independent training-seed aggregates. Changes are paired by training seed. This addendum summarizes existing records; it is not a new training or evaluation run.

| Method | Environment | Return (mean ± SD) | Success % (mean ± SD) |
|---|---|---:|---:|
| Value Iteration | Original | 60.00 ± 0.00 | 100.00 ± 0.00 |
| Value Iteration | Unseen starts | 61.32 ± 0.09 | 100.00 ± 0.00 |
| Value Iteration | Stochastic | 39.27 ± 2.91 | 86.70 ± 2.68 |
| Value Iteration | Modified rewards | 44.00 ± 0.00 | 100.00 ± 0.00 |
| Q-learning | Original | 60.00 ± 0.00 | 100.00 ± 0.00 |
| Q-learning | Unseen starts | -4.41 ± 7.87 | 70.00 ± 8.04 |
| Q-learning | Stochastic | 39.82 ± 2.54 | 87.80 ± 2.59 |
| Q-learning | Modified rewards | 44.00 ± 0.00 | 100.00 ± 0.00 |
| REINFORCE | Original | 56.00 ± 5.48 | 100.00 ± 0.00 |
| REINFORCE | Unseen starts | 1.44 ± 22.14 | 71.20 ± 13.81 |
| REINFORCE | Stochastic | 34.98 ± 7.47 | 86.70 ± 4.51 |
| REINFORCE | Modified rewards | 43.20 ± 1.10 | 100.00 ± 0.00 |

## Paired robustness changes

| Method | Condition | Return change ± SD | Success change ± SD (pp) |
|---|---|---:|---:|
| Value Iteration | Unseen starts | +1.32 ± 0.09 | +0.00 ± 0.00 |
| Value Iteration | Stochastic | -20.73 ± 2.91 | -13.30 ± 2.68 |
| Value Iteration | Modified rewards | -16.00 ± 0.00 | +0.00 ± 0.00 |
| Q-learning | Unseen starts | -64.41 ± 7.87 | -30.00 ± 8.04 |
| Q-learning | Stochastic | -20.18 ± 2.54 | -12.20 ± 2.59 |
| Q-learning | Modified rewards | -16.00 ± 0.00 | +0.00 ± 0.00 |
| REINFORCE | Unseen starts | -54.56 ± 24.88 | -28.80 ± 13.81 |
| REINFORCE | Stochastic | -21.02 ± 4.71 | -13.30 ± 4.51 |
| REINFORCE | Modified rewards | -12.80 ± 4.38 | +0.00 ± 0.00 |

## Interpretation

- Original: highest observed mean success rate 100.00% (Value Iteration, Q-learning, REINFORCE). This is descriptive, not a statistical significance claim.
- Unseen starts: highest observed mean success rate 100.00% (Value Iteration). This is descriptive, not a statistical significance claim.
- Stochastic: highest observed mean success rate 87.80% (Q-learning). This is descriptive, not a statistical significance claim.
- Modified rewards: highest observed mean success rate 100.00% (Value Iteration, Q-learning, REINFORCE). This is descriptive, not a statistical significance claim.

The modified reward condition changes the return scale. Inspect success, steps, collisions and coins before interpreting lower return as poorer navigation. The held-out variants must never be used for model selection, retraining or re-planning.

## Figures

![final_robustness_returns.png](../results/final_audit/figures/final_robustness_returns.png)

![final_robustness_success.png](../results/final_audit/figures/final_robustness_success.png)

![final_delta_returns.png](../results/final_audit/figures/final_delta_returns.png)

![final_delta_success.png](../results/final_audit/figures/final_delta_success.png)

## Evidence limitations

The audit checks coverage and saved-data consistency, not experimental provenance, policy freezing in memory, failure replay or GUI correctness. Include at least two verified failure cases and the actual contribution table in the final report.
