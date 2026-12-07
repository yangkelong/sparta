#!/usr/bin/env python3
"""QK birth/reselection, event-retry and closed-system invariants.

These tests inspect real solver particle and event dumps. A newborn ID absent
from the preceding particle frame but present among this step's collision
partners proves that births become selectable before the next timestep.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import tempfile

import regression

SOURCE = Path(__file__).resolve().parents[3]
CASES = ['random', 'nearcp', 'subcell', 'subcell-retry', 'renamed-subcell']


def fixture(source, name, folder):
    data = source / 'examples/qk'
    molecule, atom = 'N2', 'N'
    if name == 'renamed-subcell':
        renamed = folder / 'renamed-species'
        renamed.mkdir(exist_ok=True)
        for filename in ['air.species', 'air.vss', 'air.tce']:
            text = re.sub(r'\bN2\b', 'Z2', (data / filename).read_text())
            text = re.sub(r'\bN\b', 'Z', text)
            (renamed / filename).write_text(text)
        data = renamed
        molecule, atom = 'Z2', 'Z'
    n = 20000 if name.endswith('retry') else 8192
    steps = 4 if name.endswith('retry') else 1
    partner = 'nearcp 8' if name == 'nearcp' else ('subcell' if 'subcell' in name else name)
    lines = [
        'seed 12345', 'dimension 3', 'boundary rr rr rr',
        'global gridcut 1.0e-5 comm/sort yes',
        'create_box 0 0.0001 0 0.0001 0 0.0001', 'create_grid 4 4 4',
        f'species {data}/air.species {molecule} {atom}',
        f'mixture air {molecule} {atom} vstream 0 0 0 temp 20000',
        f'mixture air {molecule} frac 1.0', f'mixture air {atom} frac 0.0',
        'global nrho 7.07043E22 fnum 1.0E7',
        f'collide vss air {data}/air.vss',
        f'collide_modify vibrate discrete partners {partner}',
        f'react qk {data}/air.tce', f'create_particles air n {n} twopass',
        'custom particle create tag int 0', 'variable tag particle id',
        'custom particle set tag v_tag air NULL',
        'custom particle create ia int 2', 'variable negative_tag particle -id',
        'custom particle set ia[1] v_tag air NULL',
        'custom particle set ia[2] v_negative_tag air NULL',
        'custom particle create dv float 0', 'variable dtag particle id+0.25',
        'custom particle set dv v_dtag air NULL',
        'custom particle create da float 2', 'variable dtag2 particle id+0.5',
        'variable negative_dtag particle -id-0.75',
        'custom particle set da[1] v_dtag2 air NULL',
        'custom particle set da[2] v_negative_dtag air NULL',
        'compute temp temp', 'stats 1',
        'stats_style step cpu np nattempt ncoll nreact c_temp',
        'stats_modify format float %.17g', 'timestep 7.0E-9',
        'compute coll gas/collision/tally all all id/cell id1 id2',
        'compute react gas/reaction/tally all all id/cell id1/pre id2/pre id3/post',
        'dump coll tally all 1 collisions.dump c_coll[*]',
        'dump react tally all 1 reactions.dump c_react[*]',
        'dump part particle all 1 particles.dump id type vx vy vz erot evib p_tag p_ia[1] p_ia[2] p_dv p_da[1] p_da[2]',
        'dump_modify part format float %.17g', f'run {steps}',
    ]
    return '\n'.join(lines) + '\n', n, steps


def validate(folder, ninitial, steps, require_retry):
    metrics = regression.parse((folder / 'run.screen').read_text())
    assert len(metrics['loops']) == 1 and metrics['loops'][0]['steps'] == steps
    particles = regression.checked_frames(folder / 'particles.dump', 'ATOMS')
    collisions = regression.checked_frames(folder / 'collisions.dump', 'TALLIES')
    reactions = regression.checked_frames(folder / 'reactions.dump', 'TALLIES')
    expected = list(range(steps + 1))
    assert [s for s, _, _ in particles] == expected
    assert [s for s, _, _ in collisions] == expected
    assert [s for s, _, _ in reactions] == expected
    cumulative_births = 0
    same_step_reselections = 0
    largest_collision_frame = 0
    previous_ids = set()
    initial_energy = None
    initial_tags = None
    residuals = []
    for (step, columns, rows), (_, _, cols), (_, _, reacts) in zip(particles, collisions, reactions):
        index = {name: i for i, name in enumerate(columns)}
        ids = [int(r[index['id']]) for r in rows]
        tags = []
        nuclei = 0
        energy = 0.0
        for row in rows:
            assert all(math.isfinite(float(v)) for v in row)
            species = int(row[index['type']])
            assert species in (1, 2)
            nuclei += 2 if species == 1 else 1
            mass = 4.65e-26 if species == 1 else 2.325e-26
            energy += .5 * mass * sum(float(row[index[v]]) ** 2 for v in ('vx', 'vy', 'vz'))
            energy += float(row[index['erot']]) + float(row[index['evib']])
            tag = int(row[index['p_tag']])
            assert tag == 0 or tag == int(row[index['id']]), 'custom tag detached from original particle'
            actual_custom = [float(row[index[name]]) for name in
                             ('p_ia[1]', 'p_ia[2]', 'p_dv', 'p_da[1]', 'p_da[2]')]
            expected_custom = [tag, -tag, tag + .25, tag + .5, -tag - .75] if tag else [0] * 5
            assert actual_custom == expected_custom, 'custom vector/array changed during birth or retry'
            if tag:
                tags.append(tag)
        assert nuclei == 2 * ninitial, 'nitrogen nuclei changed'
        assert len(tags) == ninitial, 'original tags lost or copied to newborns'
        if initial_tags is None:
            initial_tags = sorted(tags)
            initial_energy = energy
        assert sorted(tags) == initial_tags
        birth_counts = Counter(int(r[3]) for r in reacts if int(r[3]))
        assert len(reacts) == sum(birth_counts.values()), 'active channels must all create one particle'
        cumulative_births += len(reacts)
        assert len(rows) == ninitial + cumulative_births, 'birth tally differs from particle growth'
        unique_births = {pid for pid, number in birth_counts.items() if number == 1 and pid not in previous_ids}
        partners = {int(r[j]) for r in cols + reacts for j in (1, 2)}
        same_step_reselections += len(unique_births & partners)
        largest_collision_frame = max(largest_collision_frame, len(cols))
        # The two active N2 dissociation channels share reaction heat -1.561e-18 J.
        expected_energy = initial_energy - cumulative_births * 1.561e-18
        residual = abs(energy - expected_energy) / initial_energy
        residuals.append(residual)
        assert residual < 1.e-8, f'closed-system energy residual {residual}'
        previous_ids = set(ids)
    counts = metrics['loops'][0]['counts']
    assert counts['Gas reactions'] == cumulative_births > 0
    # gas/collision/tally excludes reacting events; the two streams partition
    # accepted collisions instead of each recording all accepted collisions.
    assert counts['Collide occurs'] == sum(len(r) for _, _, r in collisions) + cumulative_births
    assert counts['Collide attempts'] >= counts['Collide occurs'] >= cumulative_births
    assert same_step_reselections > 0, 'no newborn was selected for a collision in its birth step'
    if require_retry:
        assert largest_collision_frame > 4096, 'event-tally capacity growth was not exercised'
    return dict(metrics=metrics, same_step_newborn_reselections=same_step_reselections,
                births=cumulative_births, max_collision_tally_rows=largest_collision_frame,
                max_energy_relative_residual=max(residuals), final_particles=len(particles[-1][2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True, type=Path)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--source', default=SOURCE, type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    args = parser.parse_args()
    work = args.work_dir or Path(tempfile.mkdtemp(prefix='qk-birth-regression-'))
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    binaries = {'candidate': args.binary.resolve()}
    if args.baseline:
        binaries = {'baseline': args.baseline.resolve(), **binaries}
    failures, results = [], []
    for case in args.cases:
        runs = {}
        for label, binary in binaries.items():
            folder = work / label / case
            folder.mkdir(parents=True, exist_ok=True)
            text, initial, steps = fixture(args.source.resolve(), case, folder)
            (folder / 'in.test').write_text(text)
            command = [str(binary), '-k', 'on'] + (['g', '1'] if args.gpu else [])
            command += ['-sf', 'kk', '-pk', 'kokkos'] + (['gpu/aware', 'no'] if args.gpu else [])
            # Keep reaction storage roomy in the reference so event-overflow
            # recovery, rather than avoidable chemistry-capacity failures, is tested.
            command += ['react/retry', 'yes', 'react/extra', '2.0', '-in', 'in.test', '-log', 'run.log']
            run = subprocess.run(command, cwd=folder, env=dict(os.environ, OMP_NUM_THREADS='1'),
                                 text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
            (folder / 'run.screen').write_text(run.stdout)
            runs[label] = dict(exit_code=run.returncode, command=command)
            try:
                assert run.returncode == 0, f'exit {run.returncode}'
                runs[label].update(validate(folder, initial, steps, case.endswith('retry')))
            except (AssertionError, ValueError, IndexError, KeyError) as error:
                failures.append(f'{label}/{case}: {error}')
        if args.baseline and not args.gpu and all('metrics' in r for r in runs.values()):
            if runs['baseline']['metrics']['stats'] != runs['candidate']['metrics']['stats']:
                failures.append(f'{case}: Serial statistics differ')
            for filename in ['particles.dump', 'collisions.dump', 'reactions.dump']:
                if ((work / 'baseline' / case / filename).read_bytes() !=
                        (work / 'candidate' / case / filename).read_bytes()):
                    failures.append(f'{case}: Serial {filename} differs')
        results.append(dict(case=case, runs=runs))
        print(case, {label: r['exit_code'] for label, r in runs.items()}, flush=True)
    report = dict(binaries={k: dict(path=str(v), sha256=hashlib.sha256(v.read_bytes()).hexdigest())
                            for k, v in binaries.items()}, backend='CUDA' if args.gpu else 'Serial',
                  results=results, failures=failures)
    (work / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
    for failure in failures:
        print('FAIL:', failure)
    print('Results:', work)
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
