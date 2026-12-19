"""Replay Sudoku outcomes only. No model, original puzzles, timing or labels needed."""
import numpy as np


SEEDS = (101, 151, 211)
POOLS = ('plain', 'balanced')
ARMS = ('normal', 'saved', 'delayed', 'repeat')
WAVES, WIDTH, RESAMPLES, SEED = 80, 1024, 20000, 192074


def binary(values, shape):
    a = np.asarray(values)
    if a.shape != shape or not ((a == 0) | (a == 1)).all():
        raise ValueError(f'Expected binary outcomes, shape {shape}')
    return a.astype(np.int8)


def grid(waves, pool, arm):
    """Align the sparse records to original puzzle order within each wave."""
    shape = (len(SEEDS), WAVES, WIDTH)
    keys = ('final', 'paid', 'prior', 'hit', 'post', 'retired', 'a', 'b', 'both_duplicate',
            'hit66', 'work')
    d = {k: np.zeros(shape, np.int8) for k in keys}
    for w, wave in enumerate(waves):
        for i, seed in enumerate(SEEDS):
            policy = wave[pool]['policies'][f'{arm}-{seed}']
            d['final'][i, w] = binary(policy['correct'], (WIDTH,))
            work = np.asarray(policy['work'])
            if work.shape != (WIDTH,) or work.dtype.kind not in 'ui' or work.min() < 6 or work.max() > 126:
                raise ValueError('Work must be an integer from 6 to 126')
            d['work'][i, w] = work
            for name, end in [('late', 66), ('late74', 74)]:
                record = policy[name]
                ids = np.flatnonzero(work >= end)
                if ids.tolist() != ([] if record is None else list(record['ids'])):
                    raise ValueError(f'Paid row mismatch in {name}')
                if len(ids) == 0:
                    continue
                at = (i, w, ids)
                exact = binary(record['exact'], (len(ids), 2))
                if end == 66:
                    d['hit66'][at] = exact.any(1)
                    continue
                d['paid'][at] = 1
                d['hit'][at] = exact.any(1)
                d['a'][at], d['b'][at] = exact.T
                d['both_duplicate'][at] = binary(record['duplicate'], exact.shape).all(1)
                for k in ('prior', 'post', 'retired'):
                    d[k][at] = binary(record[k], (len(ids),))
    if (d['post'] > (d['prior'] | d['hit'])).any():
        raise ValueError('Impossible exact archive at 74')
    if ((d['work'] == 74) & (d['post'] != d['final'])).any():
        raise ValueError('Immediate and final selections disagree at exit')
    return d


def counts(mask):
    return mask.sum(axis=(1, 2), dtype=np.int64).tolist()


def summary(d):
    solved = counts(d['final'])
    visited = d['paid'].astype(bool)
    hits = d['hit'].astype(bool)
    newly_selected = visited & (d['prior'] == 0) & (d['post'] == 1)
    return dict(
        solved=solved, mean_solved=float(np.mean(solved)), percent=100*float(d['final'].mean()),
        per_fit_percent=(100*d['final'].mean(axis=(1, 2))).tolist(),
        paid=counts(visited), prior=counts(d['prior']), hit=counts(hits),
        a_only=counts(d['a'] > d['b']), b_only=counts(d['b'] > d['a']),
        hit_both=counts(d['a'] & d['b']), hit66_on_paid=counts(visited & (d['hit66'] == 1)),
        hit_after_miss66=counts(hits & (d['hit66'] == 0)),
        hit_after_miss66_wrong_prior=counts(hits & (d['hit66'] == 0) & (d['prior'] == 0)),
        both_duplicate=counts(d['both_duplicate']), post=counts(d['post']),
        newly_selected=counts(newly_selected), retained_new=counts(newly_selected & (d['final'] == 1)),
        lost_prior=counts(d['prior'] > d['post']), retired=counts(d['retired']),
        recipient_final=counts(visited & (d['final'] == 1)))


def contrast(a, b, draws, eligible=None):
    """Average fit effects within puzzle for all rows, preserving whole waves.

    For recipient-only contrasts the denominator counts paid puzzle-fit decisions.
    No independent resampling of puzzles, fit seeds or policies occurs.
    """
    delta = a-b
    if eligible is None:
        n = np.full(WAVES, len(SEEDS)*WIDTH)
    else:
        delta = delta*eligible
        n = eligible.sum(axis=(0, 2), dtype=np.int64)
    net = counts(delta)
    by_wave = delta.sum(axis=(0, 2), dtype=np.int64)
    row = dict(wins=counts(delta > 0), losses=counts(delta < 0), net=net,
               pairs=int(n.sum()), pp=None, ci=None, positive=False)
    if not n.sum():
        return row
    row['pp'] = float(100*by_wave.sum()/n.sum())
    den = n[draws].sum(1)
    if (den > 0).all():
        samples = 100*by_wave[draws].sum(1)/den
        row['ci'] = np.percentile(samples, [2.5, 97.5]).tolist()
        row['positive'] = row['ci'][0] > 0 and min(net) > 0
    return row


def direct(a, b, draws):
    """Within a schedule the two policies must start work 70 with the same recipients."""
    if any(not np.array_equal(a[k], b[k]) for k in ('paid', 'prior', 'hit66')):
        raise ValueError('Different history before the assigned intervention')
    paid = a['paid'].astype(bool)
    end = a['final'] - b['final']
    via = (a['hit'] > b['hit']) & (a['post'] > b['post']) & (end > 0)
    reverse = (a['hit'] < b['hit']) & (a['post'] < b['post']) & (end < 0)
    # Unfunded rows cannot reenter. Among those still active, the parent and
    # its priority are identical, so other rows can change later funding.
    spill = paid & (a['retired'] == 0) & (b['retired'] == 0) & (a['work'] != b['work'])
    return dict(
        visits=counts(paid), through=counts(via), reverse=counts(reverse),
        both_active_work_changed=counts(spill), both_active_more_work=counts(spill & (a['work'] > b['work'])),
        spillover_wins=counts(spill & (end > 0)), spillover_losses=counts(spill & (end < 0)),
        outside_work_changed=counts(~paid & (a['work'] != b['work'])),
        outside_wins=counts(~paid & (end > 0)), outside_losses=counts(~paid & (end < 0)),
        recipient_wins=counts(paid & (end > 0)), recipient_losses=counts(paid & (end < 0)),
        **{k: contrast(a[k], b[k], draws, paid) for k in ('hit', 'post', 'retired', 'final')})


def report(waves):
    if [w['wave'] for w in waves] != list(range(WAVES)):
        raise ValueError('Expected 80 complete ordered waves')
    names = {f'{arm}-{s}' for arm in ARMS for s in SEEDS}
    if any(set(w[pool]['policies']) != names for w in waves for pool in POOLS):
        raise ValueError('Incomplete or unexpected policy set')
    draws = np.random.default_rng(SEED).integers(0, WAVES, (RESAMPLES, WAVES))
    groups = {f'{p}/{k}': grid(waves, p, k) for p in POOLS for k in ARMS}
    final, mechanism = {}, {}
    for pool in POOLS:
        for rival in ('normal', 'delayed', 'repeat'):
            a, b = f'{pool}/saved', f'{pool}/{rival}'
            final[a+'-'+b] = contrast(groups[a]['final'], groups[b]['final'], draws)
            mechanism[a+'-'+b] = direct(groups[a], groups[b], draws)
    for left, right in [*((k, k) for k in ARMS), ('saved', 'normal')]:
        a, b = 'balanced/'+left, 'plain/'+right
        final[a+'-'+b] = contrast(groups[a]['final'], groups[b]['final'], draws)
    primary = final['plain/saved-plain/normal']['positive']
    state = all(final['plain/saved-plain/'+k]['positive'] for k in ('delayed', 'repeat'))
    balanced = final['balanced/saved-balanced/normal']['positive']
    gates = dict(primary=primary, robust_tested=primary,
                 robust=(state and balanced) if primary else None)
    return dict(
        puzzles=WAVES*WIDTH, seeds=list(SEEDS), summary={k: summary(v) for k, v in groups.items()},
        final=final, mechanism=mechanism, gates=gates,
        bootstrap=dict(unit='whole 1024-puzzle wave', draws=RESAMPLES, seed=SEED,
                       method='paired percentile, two-sided 95%, shared resamples, fixed trained fits'),
        notes=[
            'Count arrays follow seed order. The three fits share puzzles. Arm scores are percentages.',
            'A-B uses A minus B. Final effects average the three fits per puzzle before resampling.',
            'Only the ordered gates are confirmatory. After primary success require all three '
            'of plain saved over delayed, plain saved over repeat and balanced saved over normal. '
            'A null gate value means those comparisons stayed descriptive.',
            'Mechanism counts concern work 74. Paid requires funding the pair from 70 to 74. '
            'Hit means either release exact. Prior and post are the archive immediately before and after.',
            'Through requires a win in release availability, immediate archive and final selection on the same row. '
            'Outside counts include every nonrecipient in that fit. Recipient effects weight each paid decision equally.',
            'Spillover counts require recipients still active under both policies after 74 with different '
            'final work. A coincident win or loss cannot be attributed solely to reallocation.',
        ])
