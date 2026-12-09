import unittest
import numpy as np
from experiments.frozen_policy_guard import unchanged_policy

class FrozenPolicyGuardTests(unittest.TestCase):
    def test_unchanged(self):
        p={'policy':np.arange(4)}
        with unchanged_policy(lambda:p):
            int(p['policy'][0])
    def test_mutation_detected(self):
        p={'policy':np.arange(4)}
        with self.assertRaises(AssertionError):
            with unchanged_policy(lambda:p): p['policy'][0]=9
    def test_replacement_detected(self):
        p={'policy':np.arange(4)}
        with self.assertRaises(AssertionError):
            with unchanged_policy(lambda:p): p['policy']=np.arange(5)

if __name__=='__main__': unittest.main()
