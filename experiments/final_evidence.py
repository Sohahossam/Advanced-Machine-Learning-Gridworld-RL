"""Generate report-ready plots and a Markdown addendum from audited real data.
Run final_audit first. Never substitutes invented results or retrains agents.
"""
from __future__ import annotations
import argparse
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path
from experiments.final_audit import METHODS, CONDITIONS

NAMES = dict(zip(METHODS, ('Value Iteration', 'Q-learning', 'REINFORCE')))
LABELS = dict(zip(CONDITIONS, ('Original', 'Unseen starts', 'Stochastic', 'Modified rewards')))


def load_index(path, fields):
    with path.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    out={}
    for row in rows:
        key=(row['algorithm'],row['condition'])
        if key in out:
            raise ValueError(f'Duplicate summary: {key}')
        out[key]={k:float(row[k]) for k in fields}
    return out


def build_figures(summary, delta, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    x=np.arange(len(CONDITIONS)); width=.24
    for field, sd, ylabel, title, filename in [
        ('mean_reward','reward_sd','Mean episode return','Held-out return by environment','final_robustness_returns.png'),
        ('success_pct','success_sd_pp','Success rate (%)','Held-out success by environment','final_robustness_success.png')]:
        fig,ax=plt.subplots(figsize=(10,5.4),layout='constrained')
        for i,m in enumerate(METHODS):
            ax.bar(x+(i-1)*width,[summary[m,c][field] for c in CONDITIONS],width,yerr=[summary[m,c][sd] for c in CONDITIONS],capsize=3,label=NAMES[m])
        ax.set_xticks(x,list(LABELS.values())); ax.set_ylabel(ylabel); ax.set_title(title+' (mean ± SD across training seeds)'); ax.legend(); ax.grid(axis='y',alpha=.2); ax.axhline(0,color='black',linewidth=.6)
        fig.savefig(output/filename,dpi=180); plt.close(fig)
    for field, sd, ylabel, filename in [('reward_change','reward_change_sd','Change in mean return','final_delta_returns.png'),('success_change_pp','success_change_sd_pp','Change in success (percentage points)','final_delta_success.png')]:
        fig,ax=plt.subplots(figsize=(10,5.4),layout='constrained')
        x=np.arange(3)
        for i,m in enumerate(METHODS):
            ax.bar(x+(i-1)*width,[delta[m,c][field] for c in CONDITIONS[1:]],width,yerr=[delta[m,c][sd] for c in CONDITIONS[1:]],capsize=3,label=NAMES[m])
        ax.set_xticks(x,[LABELS[c] for c in CONDITIONS[1:]]); ax.set_ylabel(ylabel); ax.set_title('Paired change from original (mean ± SD across seeds)'); ax.axhline(0,color='black',linewidth=.8); ax.legend(); ax.grid(axis='y',alpha=.2)
        fig.savefig(output/filename,dpi=180); plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,default=Path('results/final_audit'))
    parser.add_argument('--docs',type=Path,default=Path('docs'))
    args=parser.parse_args(argv)
    p=args.audit
    summary=load_index(p/'robustness_summary.csv',('mean_reward','reward_sd','success_pct','success_sd_pp'))
    delta=load_index(p/'robustness_delta_summary.csv',('reward_change','reward_change_sd','success_change_pp','success_change_sd_pp'))
    if set(summary)!={(m,c) for m in METHODS for c in CONDITIONS} or set(delta)!={(m,c) for m in METHODS for c in CONDITIONS[1:]}:
        raise ValueError('Incomplete audited coverage')
    manifest=json.loads((p/'audit_manifest.json').read_text(encoding='utf-8'))
    figs=p/'figures'; figs.mkdir(exist_ok=True)
    build_figures(summary,delta,figs)
    args.docs.mkdir(parents=True,exist_ok=True)
    import os
    rel=lambda name: Path(os.path.relpath(figs/name,args.docs)).as_posix()
    lines=['# Coin Maze RL — final experimental addendum','',f"Audited episode records: **{manifest['episodes']:,}**. Method/condition/seed groups: **{manifest['groups']}**.",f"Training seeds: {', '.join(map(str,manifest['training_seeds']))}.",'','Mean and sample SD are calculated across independent training-seed aggregates. Changes are paired by training seed. This addendum summarizes existing records; it is not a new training or evaluation run.','', '| Method | Environment | Return (mean ± SD) | Success % (mean ± SD) |','|---|---|---:|---:|']
    for m in METHODS:
        for c in CONDITIONS:
            r=summary[m,c]; lines.append(f"| {NAMES[m]} | {LABELS[c]} | {r['mean_reward']:.2f} ± {r['reward_sd']:.2f} | {r['success_pct']:.2f} ± {r['success_sd_pp']:.2f} |")
    lines += ['', '## Paired robustness changes','', '| Method | Condition | Return change ± SD | Success change ± SD (pp) |','|---|---|---:|---:|']
    for m in METHODS:
        for c in CONDITIONS[1:]:
            d=delta[m,c]; lines.append(f"| {NAMES[m]} | {LABELS[c]} | {d['reward_change']:+.2f} ± {d['reward_change_sd']:.2f} | {d['success_change_pp']:+.2f} ± {d['success_change_sd_pp']:.2f} |")
    lines += ['', '## Interpretation','']
    for c in CONDITIONS:
        best=max(summary[m,c]['success_pct'] for m in METHODS)
        winners=', '.join(NAMES[m] for m in METHODS if abs(summary[m,c]['success_pct']-best)<1e-9)
        lines.append(f'- {LABELS[c]}: highest observed mean success rate {best:.2f}% ({winners}). This is descriptive, not a statistical significance claim.')
    lines += ['', 'The modified reward condition changes the return scale. Inspect success, steps, collisions and coins before interpreting lower return as poorer navigation. The held-out variants must never be used for model selection, retraining or re-planning.', '', '## Figures', '']
    for f in ['final_robustness_returns.png','final_robustness_success.png','final_delta_returns.png','final_delta_success.png']:
        lines += [f'![{f}]({rel(f)})','']
    lines += ['## Evidence limitations','', 'The audit checks coverage and saved-data consistency, not experimental provenance, policy freezing in memory, failure replay or GUI correctness. Include at least two verified failure cases and the actual contribution table in the final report.']
    (args.docs/'final_results_addendum.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    metadata={'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'note':'Current verification environment, not necessarily original training hardware.'}
    (p/'verification_environment.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    (p/'verification_dependencies.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
    print(f'Generated four figures and {args.docs / "final_results_addendum.md"}')

if __name__=='__main__': main()
