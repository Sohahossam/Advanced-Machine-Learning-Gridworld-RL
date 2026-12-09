"""Check saved NPZ model integrity and compare file hashes before/after evaluation.

Run from the repository root. This checks on-disk artifacts, not in-memory
policy mutation; the evaluator still needs an explicit parameter immutability test.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from experiments.final_audit import model_manifest


def inspect_models(root, seeds):
    import numpy as np
    manifest = model_manifest(root, seeds)
    details = {}
    for filename, digest in manifest.items():
        with np.load(filename, allow_pickle=False) as archive:
            if not archive.files:
                raise ValueError(f'{filename}: archive contains no arrays')
            arrays = {}
            for key in archive.files:
                arr = archive[key]
                if np.issubdtype(arr.dtype, np.number) and not np.isfinite(arr).all():
                    raise ValueError(f'{filename}: non-finite values in {key}')
                arrays[key] = {'shape': list(arr.shape), 'dtype': str(arr.dtype)}
            details[filename] = {'sha256': digest, 'arrays': arrays}
    return details


def compare(before, after):
    if before.keys() != after.keys():
        raise ValueError('Model manifest filenames differ')
    changed = [p for p in before if before[p]['sha256'] != after[p]['sha256']]
    if changed:
        raise ValueError('Model files changed: ' + ', '.join(changed))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, default=Path('models'))
    p.add_argument('--seeds', nargs='+', type=int, default=[42,123,256,512,1024])
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--record', type=Path)
    group.add_argument('--compare', type=Path)
    a = p.parse_args(argv)
    if len(set(a.seeds)) != len(a.seeds) or len(a.seeds) < 5:
        p.error('At least five distinct seeds are required')
    try:
        current = inspect_models(a.models, a.seeds)
        if a.record:
            a.record.parent.mkdir(parents=True, exist_ok=True)
            if a.record.exists():
                raise ValueError(f'Refusing to overwrite existing baseline {a.record}; choose a new filename')
            a.record.write_text(json.dumps(current, indent=2)+'\n', encoding='utf-8')
            print(f'PASS: opened {len(current)} NPZ archives; recorded hashes at {a.record}')
        else:
            compare(json.loads(a.compare.read_text(encoding='utf-8')), current)
            print(f'PASS: opened {len(current)} NPZ archives; all on-disk hashes unchanged')
    except (OSError, ValueError, ImportError, TypeError, KeyError) as e:
        p.exit(1, f'Model check failed: {e}\n')

if __name__ == '__main__':
    main()
