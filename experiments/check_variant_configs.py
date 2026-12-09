"""Compare JSON configuration values, with an explicit allowlist per variant.
Use complete effective configurations (not override-only fragments).
"""
import argparse
import json
from pathlib import Path

VARIANTS=('unseen_starts','stochastic','modified_rewards')

def changes(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        out={}
        for key in sorted(a.keys()|b.keys()):
            path=f'{prefix}.{key}' if prefix else key
            if key not in a or key not in b:
                out[path]={'before':a.get(key),'after':b.get(key),'presence_changed':True}
            else:
                out.update(changes(a[key],b[key],path))
        return out
    if a!=b:
        return {prefix:{'before':a,'after':b}}
    return {}

def validate(actual,allowed):
    if not actual:
        raise ValueError('No changes detected')
    unexpected=set(actual)-set(allowed)
    if unexpected:
        raise ValueError(f'Unexpected changed paths: {sorted(unexpected)}')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--configs',type=Path,default=Path('configs'))
    p.add_argument('--allow',action='append',default=[],metavar='VARIANT=JSON.PATH[,JSON.PATH]')
    p.add_argument('--output',type=Path,default=Path('results/final_audit/variant_config_diffs.json'))
    a=p.parse_args(argv)
    load=lambda name: json.loads((a.configs/(name+'.json')).read_text(encoding='utf-8'))
    allowed=dict((k,v.split(',')) for k,v in (x.split('=',1) for x in a.allow))
    original=load('original'); report={}
    for variant in VARIANTS:
        report[variant]=changes(original,load(variant))
        print(variant, json.dumps(report[variant],indent=2))
        if variant in allowed:
            validate(report[variant],allowed[variant])
    checked=set(allowed)==set(VARIANTS)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({'diffs':report,'all_variants_checked_against_explicit_allowlist':checked,'note':'Checks JSON differences only, not the actual runtime environment behavior.'},indent=2)+'\n',encoding='utf-8')
    print('PASS: all explicit allowlists satisfied' if checked else 'Inspection only: review the printed paths and supply explicit allowlists for all variants.')

if __name__=='__main__': main()
