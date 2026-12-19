"""Post hoc Sudoku proposal audit from two public outcome archives, standard library only.

Run python3 -B -m experiments.parked_trial.coverage_audit to verify.
Use --write to regenerate evidence/coverage_audit.json.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).parent
SEEDS = (101, 151, 211)
LEDGERS = {
    'consequence_reader': 'e2efd9fad0214f491fc565e8c3ec4bf20f41f385b45111ef8993601456e29104',
    'parked_trial': '04fb23992a5217d8ad5d9a3c471b59fad3660b99dbca3eb7b36ef99fdf1c431c',
}


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Archive changed at {path}')
    return data


def waves(study):
    root = HERE.parent/study/'evidence'
    ledger = json.loads(checked(root/'evaluate-cluster.json', LEDGERS[study]))
    count = 0
    for file in ledger['raw'].values():
        record = json.loads(gzip.decompress(checked(root/file, ledger['hashes'][file])))
        for w in record['waves']:
            if w['wave'] != count or not w['parity']:
                raise ValueError(f'Unexpected wave in {study}')
            yield count*1024, w['joint']
            count += 1
    if count != 80:
        raise ValueError(f'Incomplete study {study}')


def outcomes(table, i, row):
    # errors and exact are [copy][eligible rank]. Final results use the full wave.
    return dict(bundle_errors=[lane[i] for lane in table['errors']],
                immediate_exact=[lane[i] for lane in table['exact']],
                selected_after_trial=table['post'][i], final_exact=table['correct'][row],
                final_work=table['work'][row])


def summarize(counts):
    n = sum(counts.values())
    covered = sum(v for (e, hit, end), v in counts.items() if e == 0)
    released = sum(v for (e, hit, end), v in counts.items() if hit)
    both = sum(counts[0, 1, end] for end in (0, 1))
    return dict(
        rows=n, any_complete_bundle=covered, complete_bundle_pct=100*covered/n,
        any_immediate_exact=released, immediate_exact_pct=100*released/n,
        both=both, complete_without_immediate_exact=covered-both,
        immediate_exact_without_complete=released-both,
        immediate_exact_pct_given_complete=100*both/covered,
        incomplete_pct_given_immediate_exact=100*(released-both)/released,
        by_min_errors=[dict(min_errors=e, rows=sum(counts[e, h, f] for h in (0, 1) for f in (0, 1)),
                            missed_both=counts[e, 0, 0], final_only=counts[e, 0, 1],
                            immediate_only=counts[e, 1, 0], both=counts[e, 1, 1]) for e in range(6)])


def coverage():
    arms = ['frozen', *(f'paired-{s}' for s in SEEDS)]
    counts = {name: Counter() for name in arms}
    reversals = {name: {} for name in arms[1:]}
    funded = 0
    for offset, q in waves('consequence_reader'):
        funded += len(q['ids'])
        for i, row in enumerate(q['ids']):
            if q['prior'][i] or any(lane[i] for lane in q['released']):
                continue
            for name in arms:
                a = outcomes(q['policies'][name], i, row)
                e, h, f = min(a['bundle_errors']), max(a['immediate_exact']), a['final_exact']
                counts[name][e, h, f] += 1
                if name == 'frozen':
                    frozen = a
                    continue
                # The complete plan fails both endpoints. The incomplete rival wins both.
                for winner, loser, key in [(a, frozen, 'paired_wins'), (frozen, a, 'frozen_wins')]:
                    if (min(winner['bundle_errors']) > 0 and min(loser['bundle_errors']) == 0
                            and any(winner['immediate_exact']) and winner['final_exact']
                            and not any(loser['immediate_exact']) and not loser['final_exact']):
                        entry = reversals[name].setdefault(key, dict(
                            count=0, first=dict(index=offset+row, paired=a, frozen=frozen)))
                        entry['count'] += 1
    return dict(
        study='consequence_reader', total=81920, funded=funded,
        cohort='Funded at depth 10, neither copy from depth 6 released an exact grid, '
               'and the best archive immediately before the depth-10 trial was wrong.',
        definitions='Each copy gets five temporary clues. Complete means zero wrong guesses in '
                    'at least one bundle. Immediate means either copy released an exact grid '
                    'after clue removal, before selection. Final means the selected grid at exit. '
                    'The minimum error count and the release can come from different copies.',
        policies={k: summarize(v) for k, v in counts.items()},
        reversal_rule='Only the losing policy has a complete bundle. The winner alone achieves '
                      'both an immediate exact release and a final exact selection. First by index.',
        reversals=reversals)


def repeats():
    counts = {str(s): Counter() for s in SEEDS}
    witnesses = {str(s): {} for s in SEEDS}
    for offset, q in waves('parked_trial'):
        for seed, c in counts.items():
            live, saved = [q['policies'][k+'-'+seed] for k in ('live', 'keep')]
            a, b = live['late'], saved['late']
            if a is None and b is None:
                continue
            if any(a[k] != b[k] for k in ('ids', 'prior', 'edit', 'duplicate')):
                raise ValueError('Different late assignment or cohort')
            for i, row in enumerate(a['ids']):
                if a['prior'][i]:
                    continue
                c['wrong_before_late'] += 1
                if not all(a['duplicate'][i]):
                    continue
                c['both_repeated'] += 1
                c['repeat_live_exact'] += any(a['exact'][i])
                c['repeat_saved_exact'] += any(b['exact'][i])
                if (any(a['exact'][i]) and live['correct'][row]
                        and not any(b['exact'][i]) and not saved['correct'][row]):
                    witnesses[seed][offset+row] = dict(live_release=a['exact'][i],
                        saved_release=b['exact'][i], live_work=live['work'][row],
                        saved_work=saved['work'][row])
    index = min(set.intersection(*(set(rows) for rows in witnesses.values())))
    return dict(
        study='parked_trial',
        cohort='Funded at work 62 with a wrong archive. Both repeated means each of the two '
               'late inputs exactly matched one of the depth-10 inputs. The release counts '
               'refer only to these repeated pairs on the live versus saved state.',
        counts=counts, witness_rule='First row across all three fits where both inputs repeat, '
            'live releases and finishes exact and saved misses both.',
        index=index, witness_by_fit={k: rows[index] for k, rows in witnesses.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    report = dict(
        scope='Descriptive only. Each study uses distinct internal training-file puzzles. '
              'Fits repeat the same puzzles within a study. Indices are zero-based, '
              '1024 times the wave number plus the row in that wave.',
        ledger_sha256=LEDGERS, coverage=coverage(), repeats=repeats())
    path = HERE/'evidence'/'coverage_audit.json'
    if args.write:
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if json.loads(path.read_text()) != report:
        raise ValueError('Stale coverage audit')
    for name, result in report['coverage']['policies'].items():
        print(name, result['rows'], result['any_complete_bundle'], result['any_immediate_exact'],
              result['both'])


if __name__ == '__main__':
    main()
