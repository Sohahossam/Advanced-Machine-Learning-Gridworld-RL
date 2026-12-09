"""Audit held-out Coin Maze evaluation CSVs and generate seed-level robustness deltas.

Run from repository root: python -m experiments.final_audit --help
No training, model changes, or modification of original result files.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

METHODS = ('value_iteration', 'q_learning', 'reinforce')
CONDITIONS = ('original', 'unseen_starts', 'stochastic', 'modified_rewards')
ALIASES = {
    'algorithm': ('algorithm', 'method', 'agent', 'agent_name'),
    'condition': ('environment', 'condition', 'variant', 'environment_name', 'env', 'env_name'),
    'seed': ('training_seed', 'train_seed', 'model_seed', 'seed'),
    'episode': ('episode', 'episode_index', 'episode_id', 'episode_num', 'episode_number', 'eval_episode', 'evaluation_episode', 'eval_seed', 'evaluation_seed'),
    'reward': ('total_reward', 'episode_return', 'episode_reward', 'return', 'reward', 'total_return'),
    'success': ('success', 'goal_reached', 'is_success', 'successful', 'reached_goal'),
}
METHOD_ALIASES = {'vi':'value_iteration','valueiteration':'value_iteration','dp':'value_iteration','qlearning':'q_learning','ql':'q_learning','td':'q_learning','policy_gradient':'reinforce','pg':'reinforce','reinforce_agent':'reinforce'}
COND_ALIASES = {'e0':'original','baseline':'original','original_environment':'original','e1':'unseen_starts','new_starts':'unseen_starts','unseen_start':'unseen_starts','random_starts':'unseen_starts','e2':'stochastic','stochastic_transitions':'stochastic','e3':'modified_rewards','changed_rewards':'modified_rewards','reward_shift':'modified_rewards'}


def normalize(x):
    return '_'.join(str(x).strip().lower().replace('-', ' ').split())


def boolean(x):
    x = str(x).strip().lower()
    if x in ('true','1','1.0','yes'): return 1
    if x in ('false','0','0.0','no'): return 0
    raise ValueError(f'Unrecognized success value: {x!r}')


def resolve(headers, field, overrides, optional=False):
    if field in overrides:
        column = overrides[field]
        if column not in headers: raise ValueError(f'Column {column!r} not present; headers: {headers}')
        return column
    lookup = {normalize(h): h for h in headers}
    for candidate in ALIASES[field]:
        if candidate in lookup: return lookup[candidate]
    if optional: return None
    raise ValueError(f'Cannot find {field} column in {headers}; use --column {field}=ACTUAL_HEADER')


def read_rows(path, overrides=None, default_condition=None):
    overrides = overrides or {}
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames: raise ValueError(f'{path}: empty CSV')
        cols = {k: resolve(reader.fieldnames,k,overrides,optional=(k=='condition' and default_condition is not None)) for k in ALIASES}
        rows = []
        for i,r in enumerate(reader,2):
            try:
                a=normalize(r[cols['algorithm']]); a=METHOD_ALIASES.get(a,a)
                c=normalize(r[cols['condition']]) if cols['condition'] else default_condition
                c=COND_ALIASES.get(c,c)
                if a not in METHODS or c not in CONDITIONS: raise ValueError(f'Unknown method/condition {a!r}/{c!r}')
                reward=float(r[cols['reward']]); seed=str(int(r[cols['seed']]))
                ep=r[cols['episode']].strip()
                if not ep or not math.isfinite(reward): raise ValueError('Empty episode ID or non-finite reward')
                rows.append(dict(algorithm=a,condition=c,seed=seed,episode=ep,reward=reward,success=boolean(r[cols['success']])))
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f'{path}:{i}: {exc}') from exc
    return rows


def summarize(rows, expected_seeds, minimum=100):
    groups=defaultdict(list); ids=set()
    for r in rows:
        key=(r['algorithm'],r['condition'],r['seed']); ident=(*key,r['episode'])
        if ident in ids: raise ValueError(f'Duplicate episode identity: {ident}; choose a single authoritative file per condition')
        ids.add(ident); groups[key].append(r)
    expected={(a,c,str(s)) for a in METHODS for c in CONDITIONS for s in expected_seeds}
    missing=expected-set(groups); extra=set(groups)-expected
    if missing or extra: raise ValueError(f'Coverage mismatch; missing={sorted(missing)}; unexpected={sorted(extra)}')
    inadequate={k:len(v) for k,v in groups.items() if len(v)<minimum}
    if inadequate: raise ValueError(f'Insufficient episodes: {inadequate}')
    seed_rows=[]; summaries=[]
    for a in METHODS:
        for c in CONDITIONS:
            records=[]
            for s in expected_seeds:
                g=groups[(a,c,str(s))]
                rec=dict(algorithm=a,condition=c,training_seed=s,episodes=len(g),mean_reward=mean(r['reward'] for r in g),success_pct=100*mean(r['success'] for r in g))
                records.append(rec); seed_rows.append(rec)
            rs=[r['mean_reward'] for r in records]; ss=[r['success_pct'] for r in records]
            summaries.append(dict(algorithm=a,condition=c,training_runs=len(records),episodes=sum(r['episodes'] for r in records),mean_reward=mean(rs),reward_sd=stdev(rs),success_pct=mean(ss),success_sd_pp=stdev(ss)))
    index={(r['algorithm'],r['condition']):r for r in summaries}
    seed_index={(r['algorithm'],r['condition'],r['training_seed']):r for r in seed_rows}
    deltas=[]
    for a in METHODS:
        base=index[a,'original']
        for c in CONDITIONS[1:]:
            cur=index[a,c]
            dr=[seed_index[a,c,s]['mean_reward']-seed_index[a,'original',s]['mean_reward'] for s in expected_seeds]
            ds=[seed_index[a,c,s]['success_pct']-seed_index[a,'original',s]['success_pct'] for s in expected_seeds]
            deltas.append(dict(algorithm=a,condition=c,baseline_mean_reward=base['mean_reward'],variant_mean_reward=cur['mean_reward'],reward_change=mean(dr),reward_change_sd=stdev(dr),baseline_success_pct=base['success_pct'],variant_success_pct=cur['success_pct'],success_change_pp=mean(ds),success_change_sd_pp=stdev(ds)))
    return seed_rows,summaries,deltas


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def hashes(paths):
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def model_manifest(root, seeds):
    paths=[]
    for method in METHODS:
        for seed in seeds:
            p=root/method/f'seed_{seed}.npz'
            if not p.is_file(): raise ValueError(f'Missing model: {p}')
            if p.stat().st_size == 0: raise ValueError(f'Empty model: {p}')
            paths.append(p)
    return hashes(paths)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,default=Path('results/evaluation_raw.csv'))
    p.add_argument('--variants',type=Path,default=Path('results/robustness_raw.csv'))
    p.add_argument('--output',type=Path,default=Path('results/final_audit'))
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,256,512,1024])
    p.add_argument('--minimum',type=int,default=100)
    p.add_argument('--column',action='append',default=[],metavar='FIELD=HEADER')
    p.add_argument('--models',type=Path,default=Path('models'))
    p.add_argument('--skip-model-check',action='store_true')
    args=p.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds)<5 or args.minimum<100:
        p.error('Require at least five distinct training seeds and minimum 100 episodes per condition.')
    try:
        overrides=dict(x.split('=',1) for x in args.column)
        if set(overrides)-set(ALIASES): raise ValueError('Unknown --column field')
        original=read_rows(args.original,overrides,'original')
        if any(r['condition']!='original' for r in original): raise ValueError('Original CSV contains non-original conditions')
        # If robustness file repeats baseline, use the separately designated original file only.
        variants=read_rows(args.variants,overrides)
        ignored=sum(r['condition']=='original' for r in variants)
        rows=original+[r for r in variants if r['condition']!='original']
        seeds,summary,delta=summarize(rows,args.seeds,args.minimum)
        manifest=None if args.skip_model_check else model_manifest(args.models,args.seeds)
        args.output.mkdir(parents=True,exist_ok=True)
        write_csv(args.output/'seed_summary.csv',seeds)
        write_csv(args.output/'robustness_summary.csv',summary)
        write_csv(args.output/'robustness_delta_summary.csv',delta)
        metadata={'episodes':len(rows),'ignored_duplicate_baseline_rows_from_variants':ignored,'training_seeds':args.seeds,'minimum_per_group':args.minimum,'groups':len(seeds),'input_sha256':hashes([args.original,args.variants]),'model_sha256':manifest,'model_check':'skipped' if manifest is None else 'presence, nonempty, SHA-256 only; not loading or replay','limitations':'Checks coverage and CSV statistics; does not establish policy freezing, independence, correct environment behavior, or model validity.'}
        (args.output/'audit_manifest.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
        lines=['# Final evaluation audit','',f'Validated {len(rows):,} episode rows in {len(seeds)} method/condition/seed groups.','', '| Method | Condition | Mean return ± SD | Success % ± SD |','|---|---|---:|---:|']
        for r in summary: lines.append(f"| {r['algorithm']} | {r['condition']} | {r['mean_reward']:.2f} ± {r['reward_sd']:.2f} | {r['success_pct']:.2f} ± {r['success_sd_pp']:.2f} |")
        lines += ['', '## Change from original (paired by training seed)', '', '| Method | Variant | Return change ± SD | Success change ± SD (pp) |','|---|---|---:|---:|']
        for r in delta: lines.append(f"| {r['algorithm']} | {r['condition']} | {r['reward_change']:+.2f} ± {r['reward_change_sd']:.2f} | {r['success_change_pp']:+.2f} ± {r['success_change_sd_pp']:.2f} |")
        lines += ['', 'A reduced reward schedule changes the numerical return even when navigation is unchanged. Compare success, steps, collisions and coins before attributing a decrease to behavior.', '', 'Statistics are unweighted across independent training runs; standard deviations are sample SDs. This is an audit of saved records, not a fresh experiment.']
        (args.output/'audit_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print(f'PASS: {len(rows):,} episodes, {len(seeds)} groups. Results: {args.output}')
    except (ValueError,OSError) as e: p.exit(1,f'Audit failed: {e}\n')

if __name__=='__main__': main()
