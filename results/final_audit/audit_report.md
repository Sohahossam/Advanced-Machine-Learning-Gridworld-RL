# Final evaluation audit

Validated 15,000 episode rows in 60 method/condition/seed groups.

| Method | Condition | Mean return ± SD | Success % ± SD |
|---|---|---:|---:|
| value_iteration | original | 60.00 ± 0.00 | 100.00 ± 0.00 |
| value_iteration | unseen_starts | 61.32 ± 0.09 | 100.00 ± 0.00 |
| value_iteration | stochastic | 39.27 ± 2.91 | 86.70 ± 2.68 |
| value_iteration | modified_rewards | 44.00 ± 0.00 | 100.00 ± 0.00 |
| q_learning | original | 60.00 ± 0.00 | 100.00 ± 0.00 |
| q_learning | unseen_starts | -4.41 ± 7.87 | 70.00 ± 8.04 |
| q_learning | stochastic | 39.82 ± 2.54 | 87.80 ± 2.59 |
| q_learning | modified_rewards | 44.00 ± 0.00 | 100.00 ± 0.00 |
| reinforce | original | 56.00 ± 5.48 | 100.00 ± 0.00 |
| reinforce | unseen_starts | 1.44 ± 22.14 | 71.20 ± 13.81 |
| reinforce | stochastic | 34.98 ± 7.47 | 86.70 ± 4.51 |
| reinforce | modified_rewards | 43.20 ± 1.10 | 100.00 ± 0.00 |

## Change from original (paired by training seed)

| Method | Variant | Return change ± SD | Success change ± SD (pp) |
|---|---|---:|---:|
| value_iteration | unseen_starts | +1.32 ± 0.09 | +0.00 ± 0.00 |
| value_iteration | stochastic | -20.73 ± 2.91 | -13.30 ± 2.68 |
| value_iteration | modified_rewards | -16.00 ± 0.00 | +0.00 ± 0.00 |
| q_learning | unseen_starts | -64.41 ± 7.87 | -30.00 ± 8.04 |
| q_learning | stochastic | -20.18 ± 2.54 | -12.20 ± 2.59 |
| q_learning | modified_rewards | -16.00 ± 0.00 | +0.00 ± 0.00 |
| reinforce | unseen_starts | -54.56 ± 24.88 | -28.80 ± 13.81 |
| reinforce | stochastic | -21.02 ± 4.71 | -13.30 ± 4.51 |
| reinforce | modified_rewards | -12.80 ± 4.38 | +0.00 ± 0.00 |

A reduced reward schedule changes the numerical return even when navigation is unchanged. Compare success, steps, collisions and coins before attributing a decrease to behavior.

Statistics are unweighted across independent training runs; standard deviations are sample SDs. This is an audit of saved records, not a fresh experiment.
