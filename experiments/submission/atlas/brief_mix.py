"""Read the sealed MIX1 aggregate only once it has been published locally."""
import hashlib
import json
from statistics import mean


def matched(root, a3, require, interval, score_row):
    directory = root / 'experiments/normalized/evidence'
    path = directory / 'mix.json'
    if not path.exists():
        return dict(MATCHED='', MIXROWS='', MIXNOTE='', MIXNAV='', MIXPATH='#cooperative/coverage',
                    MIXCTA='<a class="nextlink" href="#next">See the test plan →</a>',
                    MIXNEXT='<a href="#cooperative/coverage">Why test this mix? →</a>')
    result = json.loads(path.read_text())
    deploy = result['deployment']
    status = directory / 'c7.json'
    if status.exists():
        jobs = json.loads(status.read_text())['jobs']
        for job in jobs:
            if job['arm'] == 'mix' and job['id'] == str(deploy['job']) and 'aggregate' in job:
                require(job.get('verified') and job['state'] == 'COMPLETED' and
                        job['code'] == deploy['code'] and
                        job['aggregate'] == hashlib.sha256(path.read_bytes()).hexdigest(),
                        'MIX1 aggregate receipt')
    seeds = a3['seeds']
    pairs = [[s, b] for i, s in enumerate(seeds) for b in (seeds[(i+1)%3], seeds[i-1])]
    require(result['layouts'] == 1000 and result['anchors'] == seeds and
            result['ordered_pairs'] == pairs and result['primary'] == 'mix_vs_split.local.exact' and
            result['draws'] == 50000 and len(result['sealed']) == 64 and
            str(deploy['job']).isdigit(), 'incorrect MIX1 protocol')
    require(all(deploy[k] == a3['deployment'][k] for k in ('training_sha', 'test', 'train')) and
            deploy['code'] == hashlib.sha256((directory / 'mix1.sha256').read_bytes()).hexdigest(),
            'MIX1 provenance')
    require([d['seed'] for d in deploy['fits']] == seeds, 'missing MIX1 runs')
    times = []
    for d, ref in zip(deploy['fits'], a3['deployment']['fits']):
        t = d['timing']
        require(d['solver'] == ref['solver'] and d['local'] == ref['readers']['local'] and
                t['batch'] == 16 and t['per_policy_steps'] == 336 and
                all(t['probes'][key] for key in ('canonical_noise','matched_initial','live_replay','first_four')),
                'MIX1 weights or replay')
        times.append(t['live'])
    rows, extra = [], []
    board = ['<h3 class="group">Short runs · eight final grids at step 42 · same frozen local reader</h3>']
    policies = [('split','Short restarts · 8 from A', '8 × 42', '84'), ('mix','4 + 4 ensemble · A and B', '8 × 42', '84'),
                ('plain','Short restarts · one batch', '8 × 42', '42'), ('deep','4 longer starts from A', '4 × 84', '84'),
                ('one','7 + 1 ensemble · replay', '8 × 42', '—')]
    for arm, name, steps, depth in policies:
        rates = result['rates'][arm]
        n = 6000 if arm in ('mix', 'one') else 3000
        for rule in ('local', 'vote', 'energy', 'available'):
            for metric in ('exact', 'strict', 'shortest'):
                s = rates[rule][metric]
                require(s['n'] == n and s['correct'] == sum(s['per_fit_or_pair']) and
                        len(s['per_fit_or_pair']) * 1000 == n and
                        all(0 <= v <= 1000 for v in s['per_fit_or_pair']) and
                        abs(100*s['correct']/n-s['percent']) < 1e-8 and
                        s['overlooked'] == rates['available'][metric]['correct'] - s['correct'] >= 0,
                        'MIX1 inconsistent rates')
        r = rates['local']
        ms = '—'
        if arm != 'one':
            keys = ('mix_fwd','mix_rev') if arm == 'mix' else (arm,)
            values = [t[k]['ms_per_layout']['total'] for t in times for k in keys]
            require(min(values) > 0, 'MIX1 timer')
            ms = f'{mean(values):.2f}'
        if arm in ('mix', 'split'):
            title = '4 + 4 ensemble' if arm == 'mix' else 'Short restarts'
            detail = '4 from each trained EBR' if arm == 'mix' else '8 from the same EBR'
            title = f'<span>{title}<small class="source">{detail}</small></span>'
            note = ('Two independently trained EBRs each supplied four attempts. The first model’s reader selected one grid. '
                    'We averaged the six ordered pairs. Deployment needs two sets of solver weights.'
                    if arm == 'mix' else
                    'We ran the same EBR twice with four starts each. Its reader selected one grid. '
                    'We averaged results for the three independently trained EBRs.')
            note = (f'<p>{note}</p><p>Each solver trained for 50,000 updates on all 1,000 training mazes. '
                    f'The local reader trained for 9,600 updates on 800 of them. The two groups ran sequentially, '
                    f'with 42 updates per attempt and 84 in sequence. GH200, batch 16, {ms} ms per maze including selection.</p>'
                    '<a href="#mix1">Paired results and cost →</a>')
            values = {key:f"{r[key]['percent']:.2f}%" for key in ('exact','strict','shortest')}
            board.append(score_row(arm,title,note,values,(8,42),ms,arm=='mix'))
        rows.append(f"""<tr><th scope="row">{name}</th><td><strong>{r['exact']['percent']:.2f}%</strong></td>
          <td>{rates['available']['exact']['percent']:.2f}%</td><td>{r['exact']['overlooked']} / {n:,}</td>
          <td>{r['strict']['percent']:.2f}%</td><td>{r['shortest']['percent']:.2f}%</td>
          <td>{steps}</td><td>{depth}</td><td>{ms}</td></tr>""")
        exact = ' · '.join(str(v) for v in r['exact']['per_fit_or_pair'])
        extra.append(f"""<tr><th scope="row">{name}</th><td>{rates['vote']['exact']['percent']:.2f}%</td>
          <td>{rates['energy']['exact']['percent']:.2f}%</td><td>{exact}</td></tr>""")
    d = result['contrasts']['mix_vs_split']['local']['exact']
    rates = result['rates']
    ci = d['paired_ci95_pp']
    passed = ci is not None and ci[0] > 0 and min(d['by_anchor_pp']) > 0
    net = rates['mix']['local']['exact']['correct'] - 2*rates['split']['local']['exact']['correct']
    require(passed == result['passes'] and d['n'] == 6000 and d['net'] == d['gains']-d['losses'] == net
            and abs(d['change_pp']-net/60) < 1e-8 and len(d['by_anchor_pp']) == 3 and
            abs(mean(d['by_anchor_pp'])-d['change_pp']) < 1e-8, 'MIX1 primary comparison')
    estimate = (f'a 95% paired interval of {interval(ci)} percentage points' if ci is not None
                else 'no between-maze variation for an interval')
    verdict = 'met' if passed else 'missed'
    changes = ', '.join(f'{v:+.2f}' for v in d['by_anchor_pp'])
    movement = ''
    transition = result['contrasts']['mix_vs_split']['local'].get('transitions')
    if transition:
        require(result['transition_order'] == ['failure','other_strict','exact']
                and sum(map(sum,transition)) == d['n']
                and transition[0][2]+transition[1][2] == d['gains']
                and transition[2][0]+transition[2][1] == d['losses'], 'MIX1 route changes')
        movement = (f'<p>In {transition[0][2]} paired decisions, a failed route became an exact answer. '
                    f'The reverse happened {transition[2][0]} times. Among routes that were already valid, '
                    f'{transition[1][2]} switched to the reference and {transition[2][1]} switched away.</p>')
    nav = ('<div class="subnav"><a href="#mix1">Returned answer</a>'
           '<a href="#cooperative/coverage">Earlier availability replay</a></div>')
    html = f"""<section data-page id="matched" hidden>{nav}
    <div class="eyebrow">Maze-Hard &nbsp;/&nbsp; Original data &nbsp;·&nbsp; MIX1 &nbsp;·&nbsp; Job {deploy['job']}</div>
    <h1>Can a second set of weights find better answers?</h1>
    <p class="lead">A and B are independent training runs of the same EBR architecture. Each starts from random weights and trains on the same mazes. No attempt sees another’s work. A’s local reader ranks all eight grids once. Neither C6 nor C7 is active here.</p>
    <div class="attempts">
      <div class="attempt"><strong>Short restarts</strong><div class="lanes" aria-label="Eight starts from A">{'<i class="slot A">A</i>'*8}</div><span>Same reader → <b>{rates['split']['local']['exact']['percent']:.2f}%</b></span></div>
      <div class="attempt"><strong>4 + 4 ensemble</strong><div class="lanes" aria-label="Four starts from A and four from B">{'<i class="slot A">A</i>'*4}{'<i class="slot B">B</i>'*4}</div><span>Same reader → <b>{rates['mix']['local']['exact']['percent']:.2f}%</b></span></div>
      <p class="caption">One square represents one 42-step attempt. Each column keeps the same initial state and random noise across rows. The last four columns change only the trained weights. The two groups of four run one after the other on one GPU.</p>
    </div>
    <p>Returned exact accuracy changed by <strong>{d['change_pp']:+.2f} points</strong>, with {estimate}.</p>
    <div class="scroll" tabindex="0" role="region" aria-label="MIX1 returned results">
      <table class="wide"><thead><tr><th>Solver mix</th><th>Exact</th><th>Exact available</th><th>Reader misses</th>
      <th>Strict</th><th>Shortest</th><th>Starts × depth</th><th>Serial depth</th><th>ms / maze</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table>
    </div>
    <p class="caption">Exact counts returned reference matches. Available means at least one choice matched. Reader misses count cases where a matching option was passed over. Strict preserves the rest of the maze. Shortest follows the paper’s path check. Each method uses 336 solver steps. The seven-plus-one replay has no live timing.</p>
    <div class="columns equal">
      <div><h3>The result {verdict} the planned threshold</h3>
        <p>The ensemble gained {d['gains']} and lost {d['losses']} exact matches relative to short restarts over six ordered pairs on the same 1,000 public test mazes.
        We required a positive lower interval bound and improvement for each A. Changes by training seed 17, 53 and 107 were {changes} points.</p>{movement}</div>
      <div><h3>What each comparison costs</h3>
        <p>Each solver trained for 50,000 updates on all 1,000 original training mazes. Two solvers double that training cost and the weights stored. Each A uses its own reader trained for 9,600 updates. GH200 times include selection at batch 16. The two groups ran sequentially.</p></div>
    </div>
    <details class="fold"><summary>Voting, energy and individual training runs</summary>
      <p>The extra columns show how often a vote or lowest-energy decision matched the reference on those same proposals.
      The last column gives correct local-reader decisions out of 1,000, in seed order 17, 53, 107, or pair order
      17/53, 17/107, 53/107, 53/17, 107/17, 107/53.</p>
      <div class="scroll" tabindex="0" role="region" aria-label="MIX1 controls"><table class="wide"><thead><tr>
      <th>Solver mix</th><th>Vote</th><th>Lowest energy</th><th>Exact matches by run</th></tr></thead>
      <tbody>{''.join(extra)}</tbody></table></div>
      <p>The first two rows run two successive groups of four. The one-batch control runs all eight starts together.
      The deeper version supplies four grids at step 42 and four at step 84. Each single-model decision counts twice in paired comparisons.
      We resampled whole mazes 50,000 times keeping all pairs together. These intervals describe these three fits.
      The public test has been inspected before, so we still need independent replication.</p>
    </details></section>"""
    note = (f'<div class="eyebrow">4 + 4 ensemble vs short restarts</div>'
            f'<div class="number">{d["change_pp"]:+.2f} <span>points</span></div>'
            f'<p>We kept the first four starts and gave the last four to an independently trained EBR. Exact accuracy moved from '
            f'{rates["split"]["local"]["exact"]["percent"]:.2f}% to {rates["mix"]["local"]["exact"]["percent"]:.2f}%. '
            f'The reader stayed fixed. The ensemble doubles solver training and weight storage.</p>'
            f'<p class="small">We used the same 1,000 test mazes for all six pairs. The change has {estimate}. '
            '<a href="#mix1">See the comparison →</a></p>')
    return dict(MATCHED=html, MIXROWS=''.join(board), MIXNOTE=note, MIXNAV=nav, MIXPATH='#mix1',
                MIXCTA='<a class="nextlink" href="#mix1">See the returned answers →</a>',
                MIXNEXT='<a href="#mix1">Read the matched result →</a>')
