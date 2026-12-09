import unittest
from scripts.apply_final_edits import patch_timing,patch_readme
from experiments.check_variant_configs import changes,validate

SAMPLE='''def train():
    nxt, rew = build_model(config)
    start = time.perf_counter()
    policy = solve(nxt, rew)
    elapsed = time.perf_counter() - start
    return policy, elapsed
'''

class FinalEditTests(unittest.TestCase):
    def test_timer_move(self):
        updated,msg=patch_timing(SAMPLE)
        self.assertLess(updated.index('start ='),updated.index('build_model'))
        self.assertIn('return policy, elapsed',updated)
        self.assertEqual(patch_timing(updated)[0],updated)
    def test_ambiguous_timer(self):
        text=SAMPLE.replace('policy = solve','another = time.perf_counter()\n    policy = solve')
        self.assertEqual(patch_timing(text)[0],text)
    def test_readme_idempotent(self):
        source='```bash\npython -m experiments.validate\npython -m experiments.validate --update-config\n```\n'
        updated,_=patch_readme(source)
        self.assertIn('validate --episodes 4000 --update-config',updated)
        self.assertEqual(patch_readme(updated)[0],updated)
    def test_variant_diff(self):
        actual=changes({'r':{'coin':10},'cap':100},{'r':{'coin':2},'cap':100})
        self.assertEqual(set(actual),{'r.coin'})
        validate(actual,['r.coin'])
        with self.assertRaises(ValueError): validate(actual,['cap'])
    def test_extra_config_key(self):
        self.assertIn('cap',changes({}, {'cap':100}))
        with self.assertRaises(ValueError): validate({},['cap'])

if __name__=='__main__': unittest.main()
