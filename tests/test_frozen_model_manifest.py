"""Synthetic model artifacts, never real project policies."""
import tempfile
import unittest
from pathlib import Path
from experiments.final_audit import METHODS
from experiments.verify_frozen_models import inspect_models, compare

try:
    import numpy as np
except ImportError:
    np = None

@unittest.skipIf(np is None, 'NumPy required for NPZ checks')
class FrozenModelManifestTests(unittest.TestCase):
    def make_models(self, root):
        seeds=[42,123,256,512,1024]
        for method in METHODS:
            (root/method).mkdir()
            for seed in seeds:
                np.savez(root/method/f'seed_{seed}.npz', policy=np.arange(4))
        return seeds

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); seeds=self.make_models(root)
            before=inspect_models(root,seeds)
            self.assertEqual(len(before),15)
            compare(before,inspect_models(root,seeds))
            np.savez(root/METHODS[0]/'seed_42.npz',policy=np.arange(5))
            with self.assertRaisesRegex(ValueError,'changed'):
                compare(before,inspect_models(root,seeds))

    def test_non_finite(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); seeds=self.make_models(root)
            np.savez(root/METHODS[0]/'seed_42.npz',policy=np.array([np.nan]))
            with self.assertRaisesRegex(ValueError,'non-finite'):
                inspect_models(root,seeds)

if __name__=='__main__': unittest.main()
