"""Synthetic fixture tests only; not actual project results."""
import csv
import tempfile
import unittest
from pathlib import Path
from experiments.final_audit import METHODS, CONDITIONS, summarize, read_rows, model_manifest, boolean

SEEDS=[42,123,256,512,1024]

def fixture():
    return [dict(algorithm=a,condition=c,seed=str(s),episode=str(i),reward=10.0 if c=='original' else 5.0,success=1 if c=='original' else 0) for a in METHODS for c in CONDITIONS for s in SEEDS for i in range(100)]

class FinalAuditTests(unittest.TestCase):
    def test_coverage_and_deltas(self):
        seed,summary,delta=summarize(fixture(),SEEDS)
        self.assertEqual(len(seed),60); self.assertEqual(len(summary),12); self.assertEqual(len(delta),9)
        self.assertEqual(sum(r['episodes'] for r in summary),6000)
        self.assertTrue(all(r['reward_change']==-5 and r['success_change_pp']==-100 for r in delta))
    def test_missing_coverage(self):
        with self.assertRaisesRegex(ValueError,'Coverage mismatch'):
            summarize([r for r in fixture() if r['condition']!='stochastic'],SEEDS)
    def test_duplicate_episode(self):
        rows=fixture()
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            summarize(rows+[rows[0]],SEEDS)
    def test_insufficient_episodes(self):
        with self.assertRaisesRegex(ValueError,'Insufficient'):
            summarize(fixture()[1:],SEEDS)
    def test_between_seed_sd(self):
        rows=fixture()
        for r in rows:
            if r['condition']=='original' and r['seed']=='42': r['reward']=20
        _,summary,_=summarize(rows,SEEDS)
        base=summary[0]
        self.assertEqual(base['mean_reward'],12)
        self.assertAlmostEqual(base['reward_sd'],20**0.5)
    def test_csv_parser_and_aliases(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.csv'; p.write_text('method,train_seed,episode,total_reward,success\nQ-learning,42,0,3.5,True\n')
            r=read_rows(p,default_condition='original')[0]
            self.assertEqual((r['algorithm'],r['condition'],r['reward'],r['success']),('q_learning','original',3.5,1))
    def test_negative_success_rejected(self):
        with self.assertRaises(ValueError):
            boolean("-1")
    def test_model_missing(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'Missing model'):
                model_manifest(Path(d),SEEDS)

if __name__=='__main__': unittest.main()
