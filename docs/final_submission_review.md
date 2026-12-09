# AIE322 — final submission review

## Scope
This supplement is based on the earlier static review of commit `545537dee96063ad5c069e6db90a9047ea1c7bc0`. The repository could not be fetched in the current session. The new audit tools are additive and have been tested on synthetic fixtures, not on the actual repository. Do not replace existing implementation files with guessed versions. Confirm the actual assignment deadline: the supplied PDFs say 12-Dec-2025 despite Fall 2026 filenames.

## 1. Required robustness reporting
Run `python -m experiments.final_audit` to generate `results/final_audit/robustness_delta_summary.csv`, `robustness_summary.csv`, `seed_summary.csv`, and `audit_report.md` from actual saved episode records. Include the generated tables in the final report and slides. Use run-level means and sample standard deviation across the five training seeds; compute paired changes by seed. All four conditions must use the same success criterion and step cap. Do not train, tune, or re-plan on the held-out variants.

The following is a **draft cross-check using rounded summaries from the previous repository audit**, not newly measured results. Replace with regenerated exact values before submission.

| Method | Variant | Change in mean return | Change in success (percentage points) |
|---|---|---:|---:|
| Value Iteration | Unseen starts | +1.32 | 0.0 |
| Value Iteration | Stochastic | -20.73 | -13.3 |
| Value Iteration | Modified rewards | -16.00 | 0.0 |
| Q-learning | Unseen starts | -64.41 | -30.0 |
| Q-learning | Stochastic | -20.18 | -12.2 |
| Q-learning | Modified rewards | -16.00 | 0.0 |
| REINFORCE | Unseen starts | -54.56 | -28.8 |
| REINFORCE | Stochastic | -21.02 | -13.3 |
| REINFORCE | Modified rewards | -12.80 | 0.0 |

Suggested interpretation, subject to verification against the regenerated tables: all three methods reached the goal in every reported original-condition episode. Value Iteration and Q-learning obtained the highest original mean return. Value Iteration maintained goal-reaching performance under the changed starting distribution, while the model-free agents showed reduced success, plausibly due to limited training-state coverage. The stochastic dynamics reduced success for all methods. Q-learning's slight descriptive advantage under stochastic dynamics does not establish statistical superiority. Reduced coin rewards decreased numerical returns while reported success was unchanged. This is partly a change in the evaluation reward scale rather than evidence of worse navigation. Examine steps, collected coins and collisions before claiming behavioral degradation.

## 2. Value Iteration timing correction — existing code edit
In `agents/value_iteration.py`, place the overall timer immediately before the existing `build_model(...)` call, preserve its actual arguments and return values, record model construction duration immediately after it, then measure the Bellman sweeps separately. Capture total elapsed time after extracting the policy. Preserve the existing return type and append fields to the existing metadata contract only after checking its consumers.

```python
# Use the existing imports and perf_counter convention.
started = time.perf_counter()
# existing build_model(...) statement, unchanged
model_build_seconds = time.perf_counter() - started
planning_started = time.perf_counter()
# existing Bellman sweeps, unchanged
planning_seconds = time.perf_counter() - planning_started
# existing policy extraction, unchanged
training_seconds = time.perf_counter() - started
```

Record `model_build_seconds`, `planning_seconds`, and total `training_seconds` in run metadata. Make the comparison table and training-time figure use total time, or explicitly label the old number as Bellman planning only. Rerun planning timing for all five seeds under the same hardware and measurement convention. If rerunning all agents, update report, figures and raw data together. Do not invent a corrected time or silently change policies.

## 3. REINFORCE evaluation and objective — existing code/report edit
The previous inspection found greedy evaluation of the learned softmax policy. If the current implementation still uses this, include the following precise description in README, report, and slides:

> REINFORCE was trained using stochastic softmax action sampling. For the principal evaluation, a fixed greedy policy derived from the learned action probabilities was used. No policy parameters were updated during evaluation. This choice evaluates a deterministic deployment policy rather than the original stochastic training policy.

For a tabular policy the score gradient is `one_hot(action) - softmax(logits[state])`. Check whether the implementation multiplies the discounted reward-to-go by `gamma**t`. If it does not, do not claim the exact discounted start-state objective update with that factor; describe the actual reward-to-go-weighted update and any baseline/normalization used. Alternatively implement the factor, then repeat validation and training before final evaluation. Do not mix old results with a changed algorithm. Optional stochastic-policy evaluation must be separate and labeled.

## 4. Reproducibility — existing README edit
The earlier committed validation budget was 4,000 episodes per RL trial. Verify this against the latest experiment metadata. The corresponding command is:

```bash
python -m experiments.validate --episodes 4000
# Only if selecting parameters using original-environment validation:
python -m experiments.validate --episodes 4000 --update-config
```

Record exact package versions, Python version, CPU/OS, training seeds, validation seeds and final evaluation seeds. Ensure disjoint evaluation and validation streams. Document the distinction between DP model access and model-free interactions, as well as evaluation tie-breaking. Confirm how the episode cutoff is handled in each method.

## 5. Final tests requiring actual project access
- Existing test suite passes in a clean clone, including the new fixture tests.
- 15 expected saved policies load through the actual project policy loader and produce valid actions.
- Every method/seed/condition has at least 100 distinct held-out episodes; audit raw records, not just the summary.
- Compare on-disk model hashes before and after the evaluation commands. Separately assert unchanged in-memory parameters around each real evaluator call (copy the arrays before evaluation; compare with `np.testing.assert_array_equal` afterward). On-disk hashes alone are not proof of no in-memory learning.
- Assert each variant changes exactly its intended factor relative to the original (start distribution, transition dynamics, or reward schedule). Use the real config field names and compare effective configs, not just filenames.
- Replay at least two recorded failure cases using their recorded model, initial state and RNG seed; verify outcome, actions, return, and length. Explain failure mechanisms in the report.
- Assert terminal episodes cannot be stepped further without reset, or document and test the deliberate lifecycle contract.
- Confirm the GUI loads saved policies, shows all four conditions, and can play/pause/reset/step. Check the actual renderer in a real desktop session.
- Compare regenerated summary tables to all report and presentation numbers; explain any discrepancies.

## 6. Final academic requirements
Add the actual five student names and IDs plus specific evidence of contributions; use the accompanying template as a starting point, not a substitute for verified facts. Verify the report includes the objective, game map, state/action/transition/reward/termination design, environment flowchart or pseudocode, algorithm equations, setup, metrics, results, limitations, references and contribution table. Check slides for the actual results, robustness changes, two real failure cases and a demo. Do not treat file presence as proof of content quality.

## 7. GitHub housekeeping
Review old Dynamic Programming PR #1 and preserve the contribution history. If its changes are already incorporated, close as superseded rather than merging duplicate implementations. Keep the existing CI workflow; confirm its current action versions are supported and that the new tests are discovered. Use a separate feature branch and inspect `git diff` before merging.
