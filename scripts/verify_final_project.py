"""Run the final verification workflow in the local repository; fail on errors.
No training or remote operations. Optional --rerun-evaluation rewrites results.
"""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rerun-evaluation',action='store_true',help='Run existing evaluator and robustness scripts. Use a backed-up Git branch.')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,256,512,1024])
    p.add_argument('--original',default='results/evaluation_raw.csv')
    p.add_argument('--variants',default='results/robustness_raw.csv')
    p.add_argument('--column',action='append',default=[])
    a=p.parse_args()
    if not Path('agents').is_dir() or not Path('experiments').is_dir():
        p.error('Run from the original repository root, not a standalone add-on directory.')
    def run(*args):
        cmd=[sys.executable,*args]; print('\n>>>',' '.join(cmd),flush=True); subprocess.run(cmd,check=True)
    seeds=['--seeds',*map(str,a.seeds)]
    run('-m','pytest','tests/','-v')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    baseline=f'results/final_audit/models_before_{stamp}.json'
    run('-m','experiments.verify_frozen_models','--record',baseline,*seeds)
    if a.rerun_evaluation:
        run('-m','experiments.evaluate')
        run('-m','experiments.robustness')
        run('-m','experiments.verify_frozen_models','--compare',baseline,*seeds)
    else:
        print('Existing-results mode: models opened and recorded; no evaluation rerun or before/after freeze test performed.')
    args=['-m','experiments.final_audit','--original',a.original,'--variants',a.variants,*seeds]
    for c in a.column: args.extend(['--column',c])
    run(*args)
    run('-m','experiments.final_evidence')
    print('Verification workflow completed. Review the actual results and finish the manual acceptance checks in docs/final_submission_review.md.')

if __name__=='__main__': main()
