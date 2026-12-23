"""Show the C8 screen only after checking the final models and scored decisions."""
from datetime import datetime
import hashlib
import json
import math
from statistics import mean


ARMS = ['tied_mean', 'tied_pair', 'split_mean', 'split_pair']
ORDERS = ['aa', 'ab', 'ba', 'bb']
RULES = ['local', 'vote', 'energy', 'available']
PRIMARY = ['split_pair_mix_vs_aa', 'split_pair_mix_vs_bb']


def _check(ok, message):
    if not ok:
        raise ValueError('C8 notebook verification failed. ' + message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _manifest(path):
    return {entry: digest for digest, entry in (line.split() for line in path.read_text().splitlines())}


def _verify(folder, raw):
    d = json.loads(raw)
    run = d['deployment']
    jobs = json.loads((folder/'c8.json').read_text())['jobs']
    ids = {j['id']: j for j in jobs}
    _check(len(ids) == len(jobs), 'duplicate job')

    def complete(job, arm, tag):
        j = ids.get(job)
        _check(j and job.isdigit() and j['arm'] == arm and j['version'] == tag
               and j['state'] == 'COMPLETED' and j['exit'] == '0:0' and j['verified'] is True
               and not j.get('error') and j['stage'] == 'complete'
               and j['parent'] == j['parents'] and j['code'] == _sha((folder/(tag+'.sha256')).read_bytes()),
               'unverified job or code for '+arm)
        return j

    ev = complete(run['job'], 'score', 'c8score1')
    _check(ev['aggregate'] == _sha(raw) and ev['code'] == run['code']
           and ev['sealed'] == d['sealed'] == _sha((json.dumps(run, indent=2, allow_nan=False)+'\n').encode()),
           'aggregate or deployment digest')
    _check(ev['parent'] == ':'.join(f['job'] for f in run['fits'])
           and run['fit_code'] == _manifest(folder/'c8score1.sha256')['fit.txt'], 'fit order')
    for arm, f in zip(ARMS, run['fits'], strict=True):
        j = complete(f['job'], arm, 'c8fit1')
        split = arm.startswith('split')
        _check(f['arm'] == arm and j['weights'] == f['solver'] and j['code'] == run['fit_code']
               and j['seed'] == 17 and j['step'] == j['checkpoint_step'] == 50000
               and j['paired_layouts'] == 32 and j['parameters'] == f['parameters']
               and f['parameters']['native'] == 1773064
               and f['parameters']['total'] == (2297352 if split else 1773064)
               and j['final_roles'] == f['roles'] and (f['roles']['a'] != f['roles']['b']) == split,
               'solver or role mismatch')
    source = (folder/'score.json').read_bytes()
    _check(_sha(source) == _manifest(folder/'score_receipts.sha256')['aggregate.json'], 'A3 digest')
    a3 = json.loads(source)['deployment']
    original = a3['fits'][0]
    _check(run['reader_source'] == a3['training_sha'] and run['reader_job'] == a3['train']
           and run['test'] == a3['test'] and run['reader'] == original['readers']['local']
           and original['seed'] == run['seed'] == 17
           and all(run['original'][k] == original[k] for k in ('seed','job','status','solver'))
           and d['matches_mix1_counts'] is True
           and d['first_draw_original']['correct']['local'][:2] == [884,946]
           and d['first_draw_original']['correct']['available'][0] == 924, 'original EBR or reader')
    _check(d['task'] == 'Maze-Hard' and d['stage'] == 'C8' and d['arms'] == ARMS
           and d['layouts'] == 1000 and d['draws_per_layout'] == 3
           and d['policies'] == run['policies'] == ORDERS
           and d['metrics'] == ['exact','strict','shortest'] and d['selectors'] == RULES
           and d['bootstrap'] == dict(draws=50000,rng=2145307,unit='whole layout',level=.95)
           and d['primary'] == PRIMARY and 'GH200' in run['environment']['gpu']
           and (run['steps'],run['depth'],run['serial_depth']) == (336,42,84), 'study design')
    _rates(d)
    return d, _times(run), datetime.fromisoformat(ev['end']).strftime('%d %b %Y')


def _rates(d):
    def row(r, n):
        _check(r['n'] == n, 'denominator')
        for rule in RULES:
            hits = r['correct'][rule]
            _check(len(hits) == 3 and 0 <= hits[0] <= hits[1] <= hits[2] <= n
                   and all(x <= a and abs(100*x/n-p) < 1e-6 for x,a,p in zip(
                       hits, r['correct']['available'], r['percent'][rule], strict=True)), 'rate or count')
    row(d['original'], 3000)
    for arm in ARMS:
        a = d['rates'][arm]
        for order in ORDERS:
            row(a[order], 3000)
            if arm.startswith('tied'):
                _check(a[order] == a['aa'], 'tied assignments disagree')
        row(a['mix'], 6000)
        for rule in RULES:
            _check(a['mix']['correct'][rule] == [x+y for x,y in zip(
                a['ab']['correct'][rule],a['ba']['correct'][rule], strict=True)], 'two role orders')

    def contrast(key, base, method, i):
        p = d['contrasts'][key]
        c = p[method+'_'+d['metrics'][i]]
        left = d['rates']['split_pair']['mix']['correct'][method][i]
        right = base['correct'][method][i] * (6000//base['n'])
        ci = c['paired_ci95_pp']
        _check(p['n'] == 6000 and left-right == c['gains']-c['losses']
               and abs((left-right)/60 - c['change_pp']) < 1e-6
               and len(ci) == 2 and ci[0] <= ci[1], 'paired differences')
        return ci[0] > 0

    for method in ('available','local'):
        checks = [contrast(k, d['rates']['split_pair'][k[-2:]], method, 0) for k in PRIMARY]
        _check(d['gate'][method+'_exact'] is all(checks), 'primary comparison')
        contrast('split_pair_mix_vs_split_mean_mix', d['rates']['split_mean']['mix'], method, 0)
        for i in (0,1):
            contrast('split_pair_mix_vs_original', d['original'], method, i)
    _check(d['gate'] == {'available_exact':True, 'local_exact':False} and d['passes'] is False,
           'review conclusions before publishing a different result')


def _times(run):
    times, seen = {}, set()
    for rec in run['records']:
        arm, repeat = rec['name'], rec['repeat']
        t = rec['timing']
        probes = {'canonical_noise','matched_initial','live_replay'}
        if arm != 'original':
            probes.add('role_halves')
        if arm.startswith('tied'):
            probes.add('tied_equal')
        _check((arm,repeat) not in seen and repeat == t['repeat'] and t['seed'] == 17
               and t['batch'] == 16 and t['padded'] == 8 and t['logical_depth'] == 42
               and t['serial_depth'] == 84 and t['per_policy_steps'] == 336
               and all(t['probes'].get(key) is True for key in probes)
               and set(t['live']) == ({'aa'} if arm == 'original' else set(ORDERS)), 'matched timing')
        seen.add((arm, repeat))
        for order, entry in t['live'].items():
            ms = entry['ms_per_layout']
            _check(entry['layouts'] == 1000 and entry['batches'] == 63
                   and all(math.isfinite(ms[k]) and ms[k] > 0 for k in ('total','generation','reader'))
                   and math.isclose(ms['total'],ms['generation']+ms['reader']), 'elapsed time')
            times.setdefault((arm, order), []).append(ms['total'])
    _check(seen == {(a,i) for a in [*ARMS,'original'] for i in range(3)}, 'timing repeats')
    for arm in ARMS:
        times[arm,'mix'] = times[arm,'ab'] + times[arm,'ba']
    return {k:mean(v) for k,v in times.items()}


def _row(d, times, arm, order, label):
    r = d['original'] if arm == 'original' else d['rates'][arm][order]
    return score_row(f'c8-{arm}-{order}', label, r, times[arm,order], (arm,order)==('split_pair','mix'))


def score_row(key, label, r, timing, highlight):
    p, c = r['percent'], r['correct']
    found, chosen = c['available'], c['local']
    n = r['n']
    retrieval = (f'{100*chosen[1]/found[1]:.2f}%' if found[1] else 'undefined')
    featured = ' featured' if highlight else ''
    return f"""<details class="score{featured}" id="row-{key}">
      <summary class="line"><span class="method">{label}</span>
        <span>{p['available'][1]:.2f}%</span><span class="exact">{p['local'][1]:.2f}%</span>
        <span class="reference-found">{p['available'][0]:.2f}%</span><span>{p['local'][0]:.2f}%</span>
        <span class="c8-time">{timing:.2f}</span></summary>
      <div class="expanded">
        <p><b>Strict retrieval when available</b> · {chosen[1]:,} of {found[1]:,} ({retrieval}). The reader missed {found[1]-chosen[1]:,} opportunities. Across all {n:,} decisions, {n-found[1]:,} had no strict solution to choose.</p>
        <p>The attempts found the exact reference {found[0]:,} times ({p['available'][0]:.2f}%). The reader chose it {chosen[0]:,} times.</p>
        <p>The paper’s more permissive shortest-path check accepted {p['local'][2]:.2f}% of the reader’s returns. On the same grids, voting gave {p['vote'][0]:.2f}% exact and choosing the lowest energy gave {p['energy'][0]:.2f}% exact.</p>
        <p>8 × 42 = 336 solver steps. Generation and selection took {timing:.2f} ms per maze.</p>
      </div></details>"""


def score_board(rows):
    return """<div class="board c8-panel">
      <div class="line labels"><span>Attempts</span><span>Strict<br>found</span><span>Strict<br>returned</span>
        <span class="reference-found">Exact<br>found</span><span>Exact<br>returned</span>
        <span class="c8-time">ms / maze</span></div>""" + ''.join(rows) + '</div>'


def _board(d, times, rows):
    return score_board(_row(d,times,*row) for row in rows)


def _audit(folder, d):
    path = folder/'c8_audit.json'
    if not path.is_file():
        return '', ''
    a = json.loads(path.read_text())
    run = d['deployment']
    jobs = json.loads((folder/'c8.json').read_text())['jobs']
    ev = next(j for j in jobs if j['id'] == run['job'])
    _check(a['exploratory'] is True and a['job'] == run['job'] and a['test'] == run['test']
           and a['aggregate'] == ev['aggregate'] and a['receipts'] == ev['receipts']
           and a['outcomes'] == d['outcomes'], 'audit provenance')
    for arm in ('tied_mean', 'tied_pair'):
        row = d['rates'][arm]['aa']
        errors = a['damage'][arm]
        hits = row['correct']['local']
        only_endpoints = sum(v for k,v in errors.items() if k.startswith(('start_to_', 'goal_to_')))
        _check(row['n'] == errors['n'] and hits[2]-hits[1] == errors['picked_damaged']
               == errors['one_cell_only'] == errors['bad_cells'] == only_endpoints,
               'endpoint errors')
    for arm in ('split_pair','split_mean'):
        row = d['rates'][arm]['mix']
        pref = a['preference'][arm]
        c = pref['exact']
        selected, available = row['correct']['local'][0], row['correct']['available'][0]
        shared_ref = available - c['A_only'] - c['B_only']
        selected_from_shared = selected - c['A_only_selected'] - c['B_only_selected']
        _check(pref['n'] == row['n'] and 0 <= selected_from_shared <= shared_ref
               and all(0 <= c[k+'_only_selected'] <= c[k+'_only'] for k in ('A','B')),
               'role-specific choices')
    paired, ordinary = (a['preference'][arm]['exact'] for arm in ('split_pair','split_mean'))
    missed = (f'<p><b>When just one role found the reference.</b> In the mixed C8 sets with paired training, '
              f'the reader chose it in {paired["A_only_selected"]} of {paired["A_only"]} A-only cases and '
              f'{paired["B_only_selected"]} of {paired["B_only"]} B-only cases. With ordinary training the pattern reversed '
              f'({ordinary["A_only_selected"]} of {ordinary["A_only"]} for A and '
              f'{ordinary["B_only_selected"]} of {ordinary["B_only"]} for B). '
              'These exploratory counts describe the choices. They do not identify their cause.</p>')
    damage = (f'<p><b>Why the controls merit caution.</b> In the shared models, the reader sometimes returned a '
              'shortest route that changed the start or goal cell. This happened in '
              f'{a["damage"]["tied_mean"]["picked_damaged"]:,} of 3,000 decisions with ordinary training and '
              f'{a["damage"]["tied_pair"]["picked_damaged"]:,} of 3,000 with paired training. '
              'The permissive path check accepts those outputs. The strict check rejects them.</p>')
    return missed, damage


def _repeats(folder, d):
    path = folder/'c8_repeat.json'
    if not path.is_file():
        return ''
    a = json.loads(path.read_text())
    job = d['deployment']['job']
    ev = next(j for j in json.loads((folder/'c8.json').read_text())['jobs'] if j['id']==job)
    _check(a['exploratory'] and a['job']==job and a['receipts']==ev['receipts']
           and a['draws']==3 and a['unit']=='maze', 'cross-draw provenance')
    trial = a['split_pair']
    missed = trial['missed_exact']
    c = d['rates']['split_pair']['mix']['correct']
    _check(missed['total']==missed['valid_alternative']+missed['strict_failure']
           ==c['available'][0]-c['local'][0] and 0<=missed['strict_failure']<=c['available'][1]-c['local'][1],
           'cross-draw missed answers')

    def describe(label):
        value = trial['exact'][label+'_only']
        n = value['fresh_comparisons']
        counts = value['successes']
        _check(0<value['layouts']<=value['events']<=6*value['layouts'] and n==4*value['events']
               and all(0<=v<=n for v in counts.values()), 'fresh comparisons')
        return (f'<tr><th scope="row">Only {label}</th><td>{value["layouts"]}</td>'
                f'<td>{counts["A"]:,} / {n:,} ({100*counts["A"]/n:.1f}%)</td>'
                f'<td>{counts["B"]:,} / {n:,} ({100*counts["B"]/n:.1f}%)</td></tr>')

    return f"""<details class="fold" id="c8-repeat"><summary>Do the same roles succeed again with fresh noise?</summary>
      <p>For each maze, we gave A and B the same four starts. When just one role found the reference, we checked both roles on the same maze with four fresh groups of four starts from the other two draws. This exploratory comparison uses the paired C8 model. No reader chooses the winner.</p>
      <div class="scroll" tabindex="0" role="region" aria-label="C8 repeat success">
      <table class="c8-intervals"><thead><tr><th>Found it first</th><th>Mazes</th><th>A on fresh starts</th><th>B on fresh starts</th></tr></thead>
      <tbody>{describe('A')}{describe('B')}</tbody></table></div>
      <p>Each role tended to succeed again on the mazes where it had an advantage. The counts reuse mazes and a maze can appear in both rows. These are fresh noise draws on the same trained model. Whether the effect survives retraining is the question for C9.</p>
      <p><b>What can the reader recover?</b> Across the 6,000 mixed decisions above, the reader missed an available reference {missed["total"]} times. In {missed["valid_alternative"]} of those cases it chose a different valid shortest route. In {missed["strict_failure"]} it failed the strict check. Matching the supplied grid and finding a valid path are different objectives.</p>
    </details>"""


def _results(d, times, date, audit, repeats, after_c9):
    heading = 'h2 class="previous"' if after_c9 else 'h1'
    missed, damage = audit
    main = _board(d, times, [
        ('original','aa','Original EBR'), ('split_pair','aa','8 from A'),
        ('split_pair','bb','8 from B'), ('split_pair','mix','4 A + 4 B')])
    controls = _board(d, times, [
        ('tied_mean','aa','Shared · ordinary'), ('tied_pair','aa','Shared · paired'),
        ('split_mean','aa','Ordinary · 8 A'), ('split_mean','bb','Ordinary · 8 B'),
        ('split_mean','mix','Ordinary · 4 A + 4 B')])

    def effect(name, metric):
        c = d['contrasts'][name][metric]
        lo,hi = c['paired_ci95_pp']
        return f'{c["change_pp"]:+.2f} ({lo:+.2f} to {hi:+.2f})'.replace('-','−')

    pairs = [('8 from A',PRIMARY[0]), ('8 from B',PRIMARY[1]),
             ('Original EBR','split_pair_mix_vs_original'),
             ('4 A + 4 B, ordinary training','split_pair_mix_vs_split_mean_mix')]
    comparison = ''.join(
        f'<tr><th scope="row">{title}</th><td>{effect(key,"available_exact")}</td>'
        f'<td>{effect(key,"local_exact")}</td></tr>' for title,key in pairs)
    ordinary = d['rates']['split_mean']['mix']['percent']
    reference = d['original']['percent']
    trial = d['rates']['split_pair']['mix']['percent']
    delta = d['contrasts'][PRIMARY[1]]['available_exact']['change_pp']
    return f"""<div class="latest" id="c8-results">
    <div class="eyebrow">Maze-Hard &nbsp;/&nbsp; C8 · One training seed · {date}</div>
    <{heading}>Can one solver learn two search strategies?</{"h2" if after_c9 else "h1"}>
    <p class="lead">C8 gives a single Energy-Based Reasoner (EBR) two roles, A and B. Each uses different weights to combine the same kinds of features from step one. They share the rest of the model. We gave each maze eight attempts and asked a frozen reader to choose one grid.</p>
    <div class="columns">
      <div>
        <div class="byline"><h2>Eight attempts of 42 steps</h2><span class="muted">Open a row for retrieval and timing</span></div>
        <p class="small"><b>Found</b> means any attempt succeeded. <b>Returned</b> scores the reader’s choice. Strict accepts any shortest route with all other cells intact. The original C8 test required the exact reference.</p>
        {main}
        <p class="caption">Original EBR is a separate baseline. All three C8 rows use the same model trained with paired credit. They change only which roles supply the attempts. All rows use 336 solver steps per maze and the original EBR’s reader.</p>
      </div>
      <aside>
        <div class="eyebrow">More references found than with B alone</div>
        <div class="number">{delta:+.2f} <span>points</span></div>
        <p>Mixing the two roles found more reference grids than either role alone. The gains in exact returns were uncertain. <b>C8 missed the full success criterion.</b></p>
        <p class="small">Compared with the original EBR, returned exact accuracy moved from {reference['local'][0]:.2f}% to {trial['local'][0]:.2f}% and strict accuracy from {reference['local'][1]:.2f}% to {trial['local'][1]:.2f}%. Both differences are uncertain.</p>
      </aside>
    </div>
    {repeats}
    <details class="fold" id="c8-comparisons"><summary>How reliable are the gains?</summary>
      <p>Each number is the change in percentage points for paired C8 with four attempts from each role, relative to the row shown. Parentheses give paired 95% intervals. The first two comparisons had to improve on both measures, with all four lower bounds above zero.</p>
      <div class="scroll" tabindex="0" role="region" aria-label="C8 differences in percentage points">
      <table class="c8-intervals"><thead><tr><th>Compared with</th><th>Exact found</th><th>Exact returned</th></tr></thead>
      <tbody>{comparison}</tbody></table></div>
      <p>We used the same random starts and noise across methods on 1,000 public test mazes, with three draws per maze. Each single-role row and the original EBR have 3,000 decisions. Mixed rows average both orders (A then B and B then A), giving 6,000 decisions. We resampled whole mazes 50,000 times, preserving all repeats and orders.</p>
      {missed}
      <p>Against the original EBR, the change in strict returns was {effect("split_pair_mix_vs_original","local_strict")} points. This study used a single training seed on a previously examined benchmark.</p>
    </details>
    <details class="fold" id="c8-controls"><summary>Did the paired loss help? What happened with fully shared weights?</summary>
      <p>All four C8 training runs used pairs of attempts on the same maze. <b>Ordinary</b> gives each attempt equal credit. <b>Paired</b> gradually gives more credit to the attempt closer to the supplied grid. <b>Shared</b> uses identical weights for every attempt. The last three rows use the two-role solver with ordinary training.</p>
      {controls}
      <p>Even with ordinary training, mixing roles found the reference in {ordinary['available'][0]:.2f}% of decisions. Paired training reached {trial['available'][0]:.2f}%. The difference was uncertain. Both fully shared controls fell well below the original EBR. That model trained on independent rows, so comparisons with it also change the training schedule.</p>
      {damage}
    </details>
    <details class="fold" id="c8-setup"><summary>Training, transferred reader and execution time</summary>
      <p>Each solver trained from scratch for 50,000 updates on the original 1,000 training mazes with seed 17. The original EBR saw 64 independent rows per update. C8 saw 32 pairs with matched resets and independent noise. We evaluated the final moving-average weights.</p>
      <p>In each of two recurrent blocks, A and B have separate attention and feed-forward output matrices. This raises storage from 1.77 to 2.30 million parameters. Each attempt uses 1.77 million and sees only its own state.</p>
      <p>We froze the A3 local reader trained for 9,600 updates on predictions from ten checkpoints of the original EBR on 800 training mazes. This reader may favor its original solver. Comparing roles within C8 keeps the solver and reader fixed.</p>
      <p>Times include generation and selection on one GH200. We timed all 1,000 mazes per draw in batches of 16 after warm-up, including padding. Two successive groups of four attempts give 84 sequential steps. Each reported time averages the same draws and orders as the score.</p>
    </details>
    </div>"""


def result(root, after_c9=False):
    folder = root/'experiments/normalized/evidence'
    path = folder/'c8_results.json'
    if not path.is_file():
        return ''
    d, times, date = _verify(folder, path.read_bytes())
    return _results(d, times, date, _audit(folder, d), _repeats(folder, d), after_c9)
