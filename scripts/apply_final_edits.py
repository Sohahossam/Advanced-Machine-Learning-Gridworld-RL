"""Conservative, reviewable edits for the existing repository. Dry-run by default.
Never guesses the structure of a changed algorithm; no training or git operations.
"""
from __future__ import annotations
import argparse
import ast
import difflib
import re
from pathlib import Path


def call_name(node):
    if not isinstance(node, ast.Call):
        return None
    f = node.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def assignment_value(node):
    return node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None


def patch_timing(source):
    """Move a simple timer before the actual build_model assignment, if unambiguous.
    Preserve the existing clock, timer name, elapsed expression and return contract.
    This extends the original measured interval; it does not change its end point.
    """
    tree = ast.parse(source)
    candidates = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        builds = [s for s in fn.body if call_name(assignment_value(s)) == 'build_model']
        timers = [s for s in fn.body if call_name(assignment_value(s)) == 'perf_counter']
        if not builds:
            continue
        if len(builds) != 1 or len(timers) != 1:
            return source, 'Manual review required: ambiguous build_model or perf_counter statements.'
        candidates.append((fn, builds[0], timers[0]))
    if len(candidates) != 1:
        return source, 'Manual review required: expected one function with a direct build_model assignment.'
    fn, build, timer = candidates[0]
    if timer.lineno < build.lineno:
        return source, 'Timer already precedes model construction; review its end point manually.'
    if not isinstance(timer, ast.Assign) or len(timer.targets) != 1 or not isinstance(timer.targets[0], ast.Name) or timer.lineno != timer.end_lineno:
        return source, 'Manual review required: timer is not a simple single-line assignment.'
    name = timer.targets[0].id
    elapsed = [n for n in ast.walk(fn) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub) and call_name(n.left) == 'perf_counter' and isinstance(n.right, ast.Name) and n.right.id == name]
    if len(elapsed) != 1 or elapsed[0].lineno <= timer.lineno:
        return source, 'Manual review required: ambiguous elapsed-time expression.'
    intervening = fn.body[fn.body.index(build):fn.body.index(timer)]
    if any(isinstance(n, ast.Name) and n.id == name for s in intervening for n in ast.walk(s)):
        return source, 'Manual review required: timer name is used in the affected interval.'
    lines = source.splitlines(keepends=True)
    if timer.col_offset != build.col_offset or timer.lineno < 1:
        return source, 'Manual review required: incompatible indentation.'
    if ';' in lines[timer.lineno-1] or any(s is not timer and s.lineno == timer.lineno for s in fn.body):
        return source, 'Manual review required: timer shares a line with another statement.'
    old_timer = lines.pop(timer.lineno-1)
    lines.insert(build.lineno-1, old_timer)
    updated = ''.join(lines)
    ast.parse(updated)
    return updated, 'Moved existing timer before model construction; verify original end point and regenerate timing results.'


README_BLOCK = '''<!-- final-verification:start -->
## Final verification and reproducibility

Run the additional audit on the existing held-out episode records:

```bash
python -m pytest tests/ -v
python -m experiments.final_audit
python -m experiments.final_evidence
```

See [final verification instructions](FINAL_ADDON_README.md) and the generated
[results addendum](docs/final_results_addendum.md) after executing these commands.
The additional audit reports means and sample standard deviations across independent
training seeds, paired robustness changes in return and success percentage points,
and coverage of each method, seed and condition. It does not itself establish
held-out independence or in-memory policy immutability.

Value Iteration uses a known transition model, unlike the two model-free methods.
Timing comparisons must identify whether model construction and policy extraction
are included. A changed reward schedule alters the numerical return scale and is
not by itself evidence of degraded navigation.
<!-- final-verification:end -->'''


def patch_readme(source):
    # Only replace the exact plain validation command. The old audit observed 4000
    # episodes; confirm against current validation metadata before applying.
    source, count = re.subn(r'(?m)^([ \t]*python -m experiments\.validate)(?=[ \t]*(?:--update-config[ \t]*)?(?:#.*)?$)', r'\1 --episodes 4000', source)
    pattern = r'<!-- final-verification:start -->.*?<!-- final-verification:end -->'
    if re.search(pattern, source, flags=re.S):
        source = re.sub(pattern, lambda _: README_BLOCK, source, flags=re.S)
    else:
        source = source.rstrip()+'\n\n'+README_BLOCK+'\n'
    return source, f'Updated {count} plain validation command(s) and final verification section.'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Write reviewed edits (default: print diff only).')
    parser.add_argument('--confirm-validation-4000', action='store_true', help='Only use after checking the original validation metadata.')
    parser.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    plans = [(root/'agents/value_iteration.py', patch_timing)]
    if args.confirm_validation_4000:
        plans.append((root/'README.md', patch_readme))
    else:
        print('README untouched: confirm the actual validation budget first with --confirm-validation-4000.')
    blocked = False
    for path, transform in plans:
        if not path.is_file():
            print(f'MANUAL REVIEW: missing {path}'); blocked=True; continue
        source = path.read_text(encoding='utf-8')
        updated, message = transform(source)
        print(f'{path.relative_to(root)}: {message}')
        if message.startswith('Manual review'):
            blocked=True
        if updated != source:
            print(''.join(difflib.unified_diff(source.splitlines(True), updated.splitlines(True), fromfile=str(path)+' (before)', tofile=str(path)+' (after)')))
            if args.apply:
                path.write_text(updated, encoding='utf-8')
    print('Changes written; inspect git diff.' if args.apply else 'Dry run only. Add --apply after reviewing the diff.')
    if blocked:
        raise SystemExit('Some edits require manual review. See docs/final_submission_review.md.')

if __name__ == '__main__':
    main()
