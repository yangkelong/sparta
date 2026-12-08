#!/usr/bin/env python3
"""QK no-backup, fallback, zero-attempt, and checked-capacity edge cases."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import regression

CASES = ['no-retry-random', 'no-retry-nearcp', 'no-retry-subcell',
         'remain-no', 'mcf', 'one-particle', 'zero-attempt', 'excessive-capacity']


def fixture(case):
    partner = 'nearcp' if 'nearcp' in case else ('random' if 'random' in case else 'subcell')
    text = regression.make_case('qk-' + partner)
    if case == 'remain-no':
        text = text.replace('react qk', 'collide_modify remain no\nreact qk')
    if case == 'mcf':
        text = text.replace('react qk', 'collide_modify scheme mcf\nreact qk')
    if case in ['one-particle', 'zero-attempt', 'excessive-capacity']:
        text = text.replace('n 8192', 'n ' + ('1' if case == 'one-particle' else '2'))
        text = text.replace('create_grid 8 8 8', 'create_grid 1 1 1')
    if case == 'excessive-capacity':
        text = text.replace('global fnum 7.07043E5', 'global fnum 1.0E30')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--work-dir', type=Path)
    args = parser.parse_args()
    work = (args.work_dir or Path(tempfile.mkdtemp(prefix='qk-edge-regression-'))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    binaries = {'candidate': args.binary.resolve()}
    if args.baseline:
        binaries = {'baseline': args.baseline.resolve(), **binaries}
    failures, results = [], []
    for case in CASES:
        runs = {}
        for label, binary in binaries.items():
            if case == 'excessive-capacity' and label == 'baseline':
                continue  # The old implementation has no checked conversion here.
            folder = work / label / case
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'in.test').write_text(fixture(case))
            cmd = [str(binary), '-k', 'on'] + (['g', '1'] if args.gpu else [])
            cmd += ['-sf', 'kk', '-pk', 'kokkos'] + (['gpu/aware', 'no'] if args.gpu else [])
            cmd += ['react/retry', 'no' if case.startswith('no-retry') else 'yes',
                    'react/extra', '2.0', '-in', 'in.test', '-log', 'run.log']
            run = subprocess.run(cmd, cwd=folder, env=dict(os.environ, OMP_NUM_THREADS='1'),
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            (folder / 'run.screen').write_text(run.stdout)
            metrics = regression.parse(run.stdout)
            runs[label] = dict(command=cmd, exit_code=run.returncode, **metrics)
            try:
                if case == 'excessive-capacity':
                    assert run.returncode != 0
                    assert 'Invalid volume or excessive QK CSR per-cell attempt capacity' in run.stdout
                else:
                    assert run.returncode == 0, f'exit {run.returncode}'
                    assert [r['steps'] for r in metrics['loops']] == [20, 80]
                    if case in ['one-particle', 'zero-attempt']:
                        assert all(r['counts']['Collide attempts'] == 0 for r in metrics['loops'])
                        assert all(r[1] == (1 if case == 'one-particle' else 2) for r in metrics['stats'])
                    else:
                        regression.validate_run('qk-subcell', metrics, folder)
            except (AssertionError, ValueError, KeyError, IndexError) as error:
                failures.append(f'{label}/{case}: {error}')
        if args.baseline and not args.gpu and case != 'excessive-capacity':
            if runs['baseline']['stats'] != runs['candidate']['stats']:
                failures.append(case + ': Serial statistics differ')
        results.append(dict(case=case, runs=runs))
        print(case, {label: r['exit_code'] for label, r in runs.items()}, flush=True)
    report = dict(results=results, failures=failures,
                  binaries={label: dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                            for label, path in binaries.items()})
    (work / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    for failure in failures:
        print('FAIL:', failure)
    print('Results:', work)
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
