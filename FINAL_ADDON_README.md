# Coin Maze RL — final push package

This is a **non-destructive completion overlay**, not a replacement repository. It contains executable source, audit tests, an optional conservative source patcher, report/plot generation, and final documentation corrections. All files must be merged into the existing project root. The remote repository and its existing PDF/PPTX were inaccessible in this session; integration against the real code must be completed locally. No experimental results have been invented or included.

## 1. Prepare a branch and merge the ZIP

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/final-submission
```

Extract the contents of the ZIP into this root (alongside `README.md`, `agents/`, `experiments/`, `models/`). Merge folders, do not delete existing files. Review any filename conflicts; this package supersedes the earlier final verification add-on. Install the original project's dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest numpy matplotlib
```

## 2. Preview and apply existing-file corrections

Inspect `results/` validation metadata and confirm that the README reproduction command needs `--episodes 4000` (as observed in the earlier audit). If still accurate:

```bash
python scripts/apply_final_edits.py --confirm-validation-4000
python scripts/apply_final_edits.py --confirm-validation-4000 --apply
git diff -- agents/value_iteration.py README.md
```

If the validation budget differs, omit `--confirm-validation-4000` and manually update README with the actual budget. The script moves a unique simple `perf_counter()` assignment before the existing `build_model()` call, when its syntax matches. It preserves the original stopping point and return format. It stops on unexpected timing code; use `docs/final_submission_review.md` for the manual edit. Verify that timing includes policy extraction if described as total time. Report model construction/planning separately where possible, or accurately label the interval. Do not leave stale timing results presented as new measurements. If timing has changed, regenerate the actual measurements (same hardware) and dependent tables/figures. If retaining old measurements, label them as planning-only, explicitly excluding model construction.

**REINFORCE:** verify the existing evaluation policy and update the documentation with the actual action-selection rule (previous review found greedy evaluation). Do not change the policy-gradient equation just for cosmetic alignment; if the learning update changes, validate/retrain all affected policies and regenerate evaluation results. See the review document for exact wording and equations.

## 3. Verify existing models and actual results

The default workflow does not train or overwrite original results:

```bash
python scripts/verify_final_project.py
```

It executes all repository tests, opens the 15 expected numeric NPZ models, records SHA-256 hashes, audits the existing CSVs, and generates a results addendum and four plots. Default assumptions: model paths `models/<algorithm>/seed_<seed>.npz`, training seeds 42,123,256,512,1024; raw paths `results/evaluation_raw.csv`, `results/robustness_raw.csv`. If actual metadata differs, supply real paths, seeds and headers; never rename experimental records to force a pass.

```bash
python scripts/verify_final_project.py --help
python -m experiments.final_audit --help
```

For example, use `--column episode=episode_id` only if the actual CSV header is `episode_id`. The audit expects at least five distinct seeds, at least 100 unique episodes for every method/condition/seed combination, and finite rewards. If the robustness CSV repeats the baseline, it uses the separate original CSV as the authoritative baseline.

To rerun the existing final evaluation scripts with before/after **on-disk** model hash checks, use a backed-up branch:

```bash
python scripts/verify_final_project.py --rerun-evaluation
```

This may overwrite original evaluation outputs. It does not re-plan or retrain. Confirm the real evaluator is frozen and uses the original validated policies before running it. On-disk hashes cannot detect in-memory learning. To test actual numeric arrays, integrate the provided helper around the real evaluation call, using the true policy object's attributes:

```python
from experiments.frozen_policy_guard import unchanged_policy

# Example only: adapt policy_array and the evaluator call to actual code.
with unchanged_policy(lambda: {"policy": agent.policy_array}):
    evaluate_frozen_agent(agent, env)
```

Include every learned parameter (Q-table, logits, policy/value arrays as applicable). Keep RNG state separate: sampling can advance the RNG without changing learned parameters. Test the actual policy loader with all 15 models and check valid actions. For dictionary Q-tables, use the actual immutable representation or compare a deep copy rather than treating a dictionary as a NumPy array.

## 4. Verify variant isolation

```bash
python -m experiments.check_variant_configs
```

Review the actual printed changed JSON paths. If these are complete effective configs, supply allowlists of the exact permitted paths per condition. For illustration **only**, if your real keys are `start_positions`, `slip_probability`, and `rewards.coin`:

```bash
python -m experiments.check_variant_configs --allow unseen_starts=start_positions --allow stochastic=slip_probability --allow modified_rewards=rewards.coin
```

If your configs are override fragments, first merge them using the actual runtime config loader. Confirm that only one semantic factor differs, ignoring metadata labels only after inspection. This utility checks configuration JSON, not environment behavior.

## 5. Regenerate outputs after a real code or experiment change

Use the actual project command syntax (confirm with `--help` or inspect source). The prior audit identified these commands:

```bash
python -m experiments.train_all
python scripts/verify_final_project.py --rerun-evaluation
python -m experiments.generate_plots
```

Run training only if a learning change or updated measurements require it. Keep the original validated hyperparameters fixed; do not tune with final or robustness data. For timing comparisons, measure all methods under a consistent workload definition and hardware. Save each independent trained policy and update corresponding experimental records, graphs, report and slides together. If validation must be repeated, use independent validation seeds and the correct budget; never reuse held-out results for selection.

## 6. Generated files

After successful verification, the package creates:

```text
results/final_audit/
  seed_summary.csv
  robustness_summary.csv
  robustness_delta_summary.csv
  audit_manifest.json
  audit_report.md
  models_before_<timestamp>.json
  verification_environment.json
  verification_dependencies.txt
  figures/
    final_robustness_returns.png
    final_robustness_success.png
    final_delta_returns.png
    final_delta_success.png
  variant_config_diffs.json       # after variant checker
  
docs/final_results_addendum.md
```

Use these actual data tables and figures in the existing final report and PowerPoint. The Markdown addendum is generated automatically; the existing binary documents are not modified by this overlay. The verification environment metadata is not evidence of original training hardware.

## 7. Finish academic requirements

- Correct `docs/contribution_log.md` using `docs/contribution_log_final_template.md`. Insert actual names, IDs, specific work, dates, verified commits/PRs and reviewer information. Do not invent any details.
- Add explicit mean/SD and paired changes to the report and slides; explain reward-scale changes. Verify at least two actual failure trajectories by replay and explain why each failed.
- Review the MDP diagram, environment logic, algorithm equations, hyperparameters, independent evaluation protocol, limitations, references and contribution table against the assignment.
- Launch `python main.py` and manually test all three agents, four conditions, play, pause, reset and step. Record a backup demonstration if desired.
- Review the original DP PR before closing it as superseded. Preserve its contribution history. Keep CI and confirm tests pass after pushing.
- Confirm the actual submission deadline with the instructor (the uploaded specifications show 12-Dec-2025, despite Fall 2026 filenames).

## 8. Commit and push

```bash
git status --short
git diff --stat
git diff
git add .
git diff --cached --stat
git commit -m "Finalize RL reproducibility, robustness reporting and verification"
git push -u origin feature/final-submission
```

Review staged files for secrets, caches, stale models, and inconsistent results before committing. Open a pull request to `main`, wait for actual CI success, then merge after review. Do not force-push or discard team history.

## Test status of this overlay

18 synthetic/unit fixture tests passed locally. A temporary 6,000-record synthetic fixture also passed audit and generated all four figures plus the report addendum. Synthetic data and outputs are not shipped. The actual project has not been downloaded, run or modified remotely in this session. Report/PPTX and actual source integration require the real repository. The patcher and scripts are deliberately conservative rather than guessing existing APIs or fabricating experimental results.
