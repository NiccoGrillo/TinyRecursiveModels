"""Show W1 only once the scored aggregate and all parent receipts agree."""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


SEEDS = [17, 53, 107]
SCHEDULES = ((4, 84), (8, 42), (16, 21), (8, 84), (16, 42), (32, 21),
             (8, 168), (16, 84), (32, 42))
READS = {(4, 84): '21, 42, 84', (8, 42): '21, 42', (8, 84): '42, 84', (16, 84): '42, 84'}
PRIMARY = 'w16d21_vs_w8d42'


def _check(ok, message):
    if not ok:
        raise ValueError('W1 notebook verification failed. ' + message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _seal(obj):
    return _sha((json.dumps(obj, indent=2, allow_nan=False) + '\n').encode())


def _manifest(path):
    return {name: digest for digest, name in (s.split() for s in path.read_text().splitlines())}


def _verify(folder, raw):
    d = json.loads(raw)
    run = d['deployment']
    jobs = json.loads((folder/'width.json').read_text())['jobs']
    by_id = {j['id']: j for j in jobs}
    _check(len(by_id) == len(jobs), 'duplicate job')

    def job(job_id, arm, version):
        j = by_id.get(job_id)
        _check(j and job_id.isdigit() and j['arm'] == arm and j['version'] == version
               and j['state'] == 'COMPLETED' and j['exit'] == '0:0' and j['verified'] is True
               and j['stage'] == 'complete' and j['parent'] == j['parents']
               and j['code'] == _sha((folder/(version+'.sha256')).read_bytes()),
               'unverified job or code for '+arm)
        return j

    ev = job(run['job'], 'score', 'wscore1')
    _check(ev['aggregate'] == _sha(raw) and ev['code'] == run['code']
           and ev['sealed'] == d['sealed'] == _seal(run)
           and ev['timing'] == d['timing_sha'] == _seal(d['timing']), 'score or timing digest')
    _check(ev['parent'] == ':'.join(f['job'] for f in run['fits'])
           and run['fit_code'] == _manifest(folder/'wscore1.sha256')['fit.txt'], 'reader parents')
    a3_raw = (folder/'score.json').read_bytes()
    _check(_sha(a3_raw) == _manifest(folder/'score_receipts.sha256')['aggregate.json'], 'A3 digest')
    a3 = json.loads(a3_raw)['deployment']
    _check(run['test'] == a3['test'] and 'GH200' in run['environment']['gpu'], 'test or hardware')
    for seed, f, old in zip(SEEDS, run['fits'], a3['fits'], strict=True):
        j = job(f['job'], 'seed'+str(seed), 'wfit1')
        _check(j['code'] == run['fit_code'] and j['train_step'] == 9600
               and j['weights'] == f['reader'] and j['sealed'] == f['bank']
               and j['parent'] == old['job'] and f['seed'] == seed == old['seed']
               and all(f['source'][k] == old[k] for k in ('seed','job','status','solver')),
               'reader or backbone mismatch')
        _check([p['repeat'] for p in f['panels']] == [0, 1, 2]
               and all(f['probe'][k] is True for k in ('matched_initial','matched_noise',
                   'canonical_endpoint_replay','mix1_replay','packed_native_replay')), 'unmatched trials')
    _check(d['task'] == 'Maze-Hard' and d['seeds'] == SEEDS and d['layouts'] == 1000
           and d['draws_per_anchor'] == 3 and len(run['decisions']) == 9
           and d['metrics'] == run['metrics'] == ['exact','strict','shortest']
           and d['selectors'] == run['selectors'] == ['local','vote','energy','available']
           and len(d['rates']) == 23 and set(d['rates']) == set(run['policies'])
           and d['bootstrap'] == dict(draws=50000, rng=2145307, unit='whole layout', level=.95)
           and d['primary'] == PRIMARY and d['endpoint'] == 'local_exact', 'study design')
    _check_results(d)
    return d, datetime.fromisoformat(ev['end']).strftime('%d %b %Y')


def _check_results(d):
    rates = d['rates']
    for key, row in rates.items():
        n = 18000 if key.startswith('mix_') else 9000
        _check(row['n'] == n, 'wrong denominator')
        for method in ('local', 'available', 'vote', 'energy'):
            hits = row['correct'][method]
            _check(len(hits) == 3 and 0 <= hits[0] <= hits[1] <= hits[2] <= n
                   and all(x <= a and abs(100*x/n-p) < 1e-6 for x,a,p in zip(
                       hits, row['correct']['available'], row['percent'][method], strict=True)),
                   'wrong rates for '+key)
    c = d['contrasts'][PRIMARY]['local_exact']
    ci = c['paired_ci95_pp']
    delta = rates['w16d21']['correct']['local'][0] - rates['w8d42']['correct']['local'][0]
    _check(c['gains']-c['losses'] == delta and abs(c['change_pp']-delta/90) < 1e-6
           and len(c['by_anchor_pp']) == 3 and abs(mean(c['by_anchor_pp'])-delta/90) < 1e-6
           and (ci is None or len(ci) == 2 and ci[0] <= ci[1])
           and d['passes'] is (ci is not None and ci[0] > 0 and min(c['by_anchor_pp']) > 0),
           'primary contrast')
    m = d['mechanism']['exact']
    first = rates['w8d21']['correct']['available'][0]
    _check(m['n'] == 9000 == first + m['missed_at_21']
           and m['missed_at_21'] == sum(m[k] for k in ('extra_only','continuation_only','both','neither'))
           and first + m['extra_only'] + m['both'] == rates['w16d21']['correct']['available'][0]
           and first + m['continuation_only'] + m['both'] - m['lost_by_continuing']
           == rates['w8d42']['correct']['available'][0], 'recovery counts')


def _time(timing, w, depth, prefix=''):
    times = []
    for seed in SEEDS:
        t = timing[str(seed)]
        key = f'{prefix}w{w}d{depth}'
        if prefix and key not in t['canonical']:
            return '—'
        p = t['canonical'][key]
        if prefix:
            _check(prefix == 'mix_' and p['solver_blocks'] == [0]*(w//8) + [1]*(w//8),
                   'unexpected timed partner')
        _check(t['batch'] == 16 and t['batches'] == [*range(8),62]
               and t['sampled_rows'] == p['layouts'] == 136 and t['padded_rows'] == 8
               and p['width'] == w and p['logical_depth'] == depth and p['steps'] == w*depth
               and p['executed_depth'] == w*depth//4 and p['native_packed'] is False,
               'mismatched timing sample')
        if (p['paired_with_scored_policy'] is not True or p['timing_matches_scored_choices'] is not True
                or any(p[k] != 0 for k in ('grids_changed','energies_changed','choices_changed','answers_changed'))):
            return '—'
        ms = p['ms_per_layout']['total']
        _check(math.isfinite(ms) and ms > 0, 'invalid time')
        times.append(ms)
    return f'{mean(times):.2f}'


def _table(label, headers, rows):
    head = ''.join(f'<th>{x}</th>' for x in headers)
    body = ''.join('<tr><th scope="row">'+name+'</th>'+''.join(f'<td>{x}</td>' for x in cells)+'</tr>'
                   for name, *cells in rows)
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{label}">'
            f'<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def _summary(d):
    c = d['contrasts'][PRIMARY]['local_exact']
    ci = c['paired_ci95_pp']
    if d['passes']:
        headline = 'Sixteen shorter attempts returned more exact answers'
    elif ci and ci[0] > 0:
        headline = 'Shorter attempts improved the average, with gains on only some solvers'
    elif ci and ci[1] < 0:
        headline = 'Eight longer attempts returned more exact answers on average'
    else:
        headline = 'Sixteen shorter attempts fell short of the win criterion'
    interval = (f'95% interval {ci[0]:+.3f} to {ci[1]:+.3f} pp' if ci else
                'no interval because the paired difference was constant across mazes')
    deltas = ', '.join(f'{x:+.3f}' for x in c['by_anchor_pp'])
    text = (f'<b>16 × 21 versus 8 × 42.</b> Returned exact accuracy changed by '
            f'<b>{c["change_pp"]:+.3f} percentage points</b> ({interval}). '
            f'The changes for seeds 17, 53 and 107 were {deltas} pp, respectively. '
            'A win required all three to improve and the lower interval bound to exceed zero.')
    return headline, text


def _render(d, date, prefix=''):
    headline, text = _summary(d)
    rates = d['rates']
    main, controls = [], []
    for w, depth in SCHEDULES:
        key = f'w{w}d{depth}'
        label = f'{w} × {depth}'
        p = rates[key]['percent']
        main.append([label, f'{w*depth:,}', f'{p["local"][0]:.3f}%', f'{p["available"][0]:.3f}%',
                     f'{p["local"][1]:.3f}%', _time(d['timing'], w, depth)])
    for kind in ('save_', 'mix_'):
        for w, depth in SCHEDULES:
            if (kind == 'save_' and (w,depth) not in READS) or (kind == 'mix_' and w == 4):
                continue
            key = f'w{w}d{depth}'
            base, alt = (rates[k]['percent'] for k in (key, kind+key))
            change = 'Read '+READS[w,depth] if kind == 'save_' else 'Two solvers'
            controls.append([f'{w} × {depth}', change, f'{base["local"][0]:.3f}%',
                             f'{alt["local"][0]:.3f}%', f'{alt["available"][0]-base["available"][0]:+.3f}',
                             f'{alt["local"][1]-base["local"][1]:+.3f}',
                             _time(d['timing'], w, depth, kind)])
    table = _table('W1 results by schedule', ['Tries × steps', 'Total steps', 'Exact returned',
                   'Exact available', 'Strict returned', 'ms / maze'], main)
    extra = _table('W1 controls against one solver at the same schedule', ['Tries × steps',
                   'Change', 'Exact before', 'Exact after', 'Δ available (pp)', 'Δ strict (pp)', 'ms after'], controls)
    c = d['contrasts'][PRIMARY]['local_exact']
    m = d['mechanism']['exact']
    missed = [rates[k]['correct']['available'][0] - rates[k]['correct']['local'][0]
              for k in ('w8d42','w16d21')]
    found = rates['w16d21']['correct']['available'][0] - rates['w8d42']['correct']['available'][0]
    def count(delta):
        return f'<b>{abs(delta):,} {"more" if delta > 0 else "fewer"}</b>' if delta else 'the same number of'
    breakdown = (f'Compared with 8 × 42, the 16 × 21 schedule made the reference available in '
                 f'{count(found)} cases. The reader overlooked it in {count(missed[1]-missed[0])} cases. '
                 f'Overall, it returned {count(c["gains"]-c["losses"])} exact answers.')
    short, deep = (d['contrasts'][f'mix_{key}_vs_{key}'] for key in ('w16d21', 'w8d42'))
    second = (f'At 8 × 42, adding the second solver raised exact availability by '
              f'{deep["available_exact"]["change_pp"]:.2f} percentage points and exact returns by '
              f'{deep["local_exact"]["change_pp"]:.2f}. At 16 × 21, the reference was also easier to find '
              f'({short["available_exact"]["change_pp"]:+.2f} points), but exact returns changed by '
              f'{short["local_exact"]["change_pp"]:+.2f} points. The latter interval includes zero. '
              'The reader trained only on grids from the first solver.')
    return f"""<div id="w1-results">
    <div class="byline"><h2>W1 · {headline}</h2><span class="muted">{date}</span></div>
    <p>{text}</p>
    <p>Each attempt uses an Energy-Based Reasoner (EBR) trained for 50,000 updates on 1,000 Maze-Hard mazes. We reran the 8 × 42 baseline with the same new local reader used for all schedules of that solver. The reader learned to rank grids from ten training checkpoints over 9,600 updates on 800 training mazes. It never sees the step number. Each try contributes its final grid.</p>
    <p><b>Exact returned</b> counts selections matching the reference grid. <b>Exact available</b> counts cases where any attempt produced it. <b>Strict</b> accepts any shortest route with all other cells intact.</p>
    {table}
    <p>{breakdown}</p>
    <p class="caption">9,000 decisions per row across three independently trained EBRs, three matched draws and 1,000 public test mazes. We resampled whole mazes 50,000 times, holding the solvers and draws fixed. Only the 336-step comparison above was primary. We have used this test set before.</p>
    <p class="caption">Time includes generation and selection on one GH200. Running four tries at a time gives 84, 168 or 336 sequential solver steps at the three budgets. We averaged 136 timed mazes per solver on the first draw in batches of 16, including padding the last batch.{' A dash means at least one solver’s replay differed from the scored run.' if '—' in table else ''}</p>
    <details class="fold"><summary>Which answers did we recover? What if we keep earlier grids or use two solvers?</summary>
      <p><b>Finding the reference.</b> The first eight attempts missed it at step 21 in {m['missed_at_21']:,} of 9,000 cases. Eight fresh starts alone rescued {m['extra_only']:,} cases, and continuing to step 42 alone rescued {m['continuation_only']:,}. Both worked in {m['both']:,}, and neither worked in {m['neither']:,}. Continuing also lost {m['lost_by_continuing']:,} references available at step 21.</p>
      <p><b>Choosing an answer.</b> Switching from 8 × 42 to 16 × 21 gained {c['gains']:,} exact matches and lost {c['losses']:,}. The reader overlooked an available reference {missed[0]:,} and {missed[1]:,} times, respectively. On the same final grids, picking the most frequent grid gave {rates['w8d42']['percent']['vote'][0]:.3f}% and {rates['w16d21']['percent']['vote'][0]:.3f}% exact. Picking the lowest energy gave {rates['w8d42']['percent']['energy'][0]:.3f}% and {rates['w16d21']['percent']['energy'][0]:.3f}%.</p>
      <p><b>Controls.</b> Before each change, one EBR supplies only final grids. “Read” keeps grids at every listed step for the reader, increasing ranking work. “Two solvers” replaces half the attempts with a separately trained EBR and keeps the first reader. We average all six ordered pairs (18,000 decisions on the same mazes), doubling solver training and weight storage. Changes in exact availability and strict returns are relative to the single solver on that row.</p>
      <p><b>What a second solver adds.</b> {second}</p>
      {extra}
      <p class="caption">Milliseconds per maze use the timed subset above. For two solvers, we timed three of the six ordered pairs, one partner per first solver. A dash means no matched live timing.</p>
    </details>{prefix}</div>"""


def _study(root):
    folder = Path(root)/'experiments/normalized/evidence'
    path = folder/'width_results.json'
    if not path.is_file():
        return None
    return _verify(folder, path.read_bytes())


def width_result(root):
    study = _study(root)
    if not study:
        return ''
    path = Path(root)/'experiments/normalized/evidence/width_prefix.json'
    if not path.is_file():
        return _render(*study)
    raw = path.read_bytes()
    audit = json.loads(raw)
    _check(_sha(raw) == 'a3191249acc94ef21dbbfc098ed14f24c58476683943cafc8a60ee073856895c'
           and audit['exploratory'] and audit['sealed'] == study[0]['sealed'], 'step 21 replay')
    a = audit['first']
    rows = []
    for arm, name in [('high', 'Continue four highest scores'), ('low', 'Continue four lowest scores'),
                      ('fresh', 'Four new starts')]:
        found, returned, retrieval = a[arm+'_pct_found_returned_retrieval']
        rows.append([name, str(a[arm+'_rescues']), f'{found:.2f}%', f'{returned:.2f}%', f'{retrieval:.2f}%'])
    table = _table('Exploratory W1 replay with 252 solver steps', ['After step 21', 'New solves',
                   'Strict available', 'Strict returned', 'Retrieved if available'], rows)
    return _render(*study, prefix=f"""
    <details class="fold" id="w1-prefix"><summary>Can the reader tell which attempts deserve more steps?</summary>
      <p>23 December · Exploratory replay of these same 9,000 Maze-Hard decisions. We saved all eight grids at step 21. We then added four grids by spending 21 more steps on each of four attempts, either continuing them or starting again. Each option uses 252 solver steps. We reused recorded scores, so there is no live timing.</p>
      <p>New solves count cases where all eight saved grids failed the strict test and an added grid passed it. The reader chooses among the twelve grids. We measure how often a solution exists, how often the reader returns one and how often it succeeds when one exists.</p>
      {table}
      <p>The lowest four found all {a['late']} late solutions seen when continuing all eight. But adding their grids fixed {a['low_repaired']} wrong selections and displaced {a['low_spoiled']} correct ones. Saving a good grid still leaves the reader to choose it. This replay used the W1 reader trained on early grids. C10 uses a different reader.</p>
    </details>""")


def _reader_audit(folder, d):
    audit = json.loads((folder/'width_choices.json').read_text())
    _check(audit['aggregate'] == _sha((folder/'width_results.json').read_bytes())
           and audit['outcomes'] == d['outcomes'], 'audit provenance')
    for key, counts in audit['reader_errors'].items():
        hits = d['rates'][key]['correct']
        diffs = [u-v for u,v in zip(hits['available'], hits['local'], strict=True)]
        missed = counts['failed_strict_when_reference']
        _check(all(type(n) is int and n >= 0 for n in counts.values())
               and diffs[0] == missed + counts['other_strict_when_reference']
               and diffs[1] == missed + counts['failed_strict_when_only_alternative'],
               'reader error breakdown')
    return audit['reader_errors']


def latest_board(root, score_row, *, after_c8=False):
    """Keep the repeated-draw study separate from the first ensemble study."""
    study = _study(root)
    if not study:
        return ''
    d, date = study
    audit = _reader_audit(Path(root)/'experiments/normalized/evidence', d)
    rates = d['rates']
    rows = []
    for label, schedules in (
        ('336 steps · Same budget, different depths', ((4,84), (8,42), (16,21))),
        ('672 steps · Twice the work', ((16,42),)),
        ('1,344 steps · Four times the work', ((32,42),)),
    ):
        rows.append(f'<h3 class="group">{label}</h3>')
        for w, depth in schedules:
            base = f'w{w}d{depth}'
            for prefix in ('', 'mix_') if w > 4 else ('',):
                key = prefix + base
                r = rates[key]
                p, hits = r['percent'], r['correct']
                values = {m:f'{v:.2f}%' for m,v in zip(d['metrics'], p['local'], strict=True)}
                who = f'{w//2} A + {w//2} B' if prefix else f'{w} from A'
                title = f'<span>{who}<span class="source mobile-depth">{w} × {depth}</span></span>'
                if prefix:
                    c = d['contrasts'][key+'_vs_'+base]['local_exact']
                    lo, hi = c['paired_ci95_pp']
                    source = (f'Each of two independently trained EBRs supplies {w//2} attempts. '
                              'A’s reader ranks all grids. Two solvers double training and weight storage. '
                              f'Against one EBR at the same depth and number of attempts, exact accuracy changed by '
                              f'{c["change_pp"]:+.2f} points (paired 95% interval {lo:+.2f} to {hi:+.2f}).')
                else:
                    source = ('All attempts use one set of EBR weights with independent starting states and noise. '
                              'Its own reader ranks the final grids.')
                note = (f'<p><b>{w} attempts × {depth} steps = {w*depth:,} solver steps.</b> {source}</p>'
                        f'<p>The reference was available in {hits["available"][0]:,} of {r["n"]:,} decisions '
                        f'({p["available"][0]:.2f}%). The reader returned it {hits["local"][0]:,} times. '
                        f'A strict solution was available {hits["available"][1]:,} times ({p["available"][1]:.2f}%) '
                        f'and returned {hits["local"][1]:,} times. The paper’s shortest-path check passed '
                        f'in {values["shortest"]} of decisions.</p>')
                if key in audit:
                    v = audit[key]
                    note += (f'<p>When the reader passed over the reference, it chose another valid shortest route '
                             f'{v["other_strict_when_reference"]:,} times and failed the strict test '
                             f'{v["failed_strict_when_reference"]:,} times. It also missed '
                             f'{v["failed_strict_when_only_alternative"]:,} opportunities when only an alternative route was valid.</p>')
                note += (f'<p>We ran groups of four in sequence on one GH200, giving {w*depth//4} sequential steps. '
                         'The measured time includes generation and selection.</p>')
                rows.append(score_row('w1-'+key, title, note, values, (w,depth),
                                      _time(d['timing'], w, depth, prefix),
                                      key in ('mix_w8d42','mix_w32d42')))
    c = d['contrasts']['mix_w8d42_vs_w8d42']['local_exact']
    short = rates['mix_w16d21']
    missed = short['correct']['available'][1]-short['correct']['local'][1]
    title = ('<h2 class="previous">How many attempts should we run?</h2>' if after_c8 else
             '<h1>How many attempts should we run?</h1>')
    return f"""<div class="eyebrow">Maze-Hard &nbsp;/&nbsp; Independent solvers · W1 · {date}</div>
    {title}
    <p class="lead">In this separate study, A and B are independently trained copies of the same Energy-Based Reasoner (EBR). Both trained on the original 1,000 mazes. On each of 1,000 test mazes, <b>8 from A</b> means eight random starts with A. <b>4 A + 4 B</b> gives half to B. A’s reader chooses one final grid in both cases.</p>
    <div class="columns latest">
      <div>
        <div class="byline"><h2>One answer per maze</h2><span class="muted">Open a row for counts and comparisons</span></div>
        <p class="small"><b>Exact</b> requires the supplied route. <b>Strict</b> accepts any shortest route with every other cell intact. <b>Shortest</b> uses the paper’s more permissive check. We average three training runs and all six ordered pairs, with three draws per maze.</p>
        <div class="board" id="w1-board">
          <div class="line labels"><span>Attempts</span><strong>Exact</strong><span>Strict</span>
            <span class="shortest">Shortest</span><span class="effort">Tries × depth</span><span class="effort">Steps</span>
            <span>ms<span class="unit"> / maze</span></span></div>
          {''.join(rows)}
        </div>
        <p class="caption">Selected schedules from W1. Time includes generation and selection on a GH200. We timed 136 mazes per first solver on the first draw, including three of the six ordered pairs. <a href="#w1">All schedules and controls →</a></p>
        <details class="fold"><summary>How were these models trained and compared?</summary>
          <p>Each solver trained for 50,000 updates on the original split. For each solver, a local reader trained for 9,600 updates on its predictions from ten checkpoints on 800 training mazes. It saw grids from steps 21, 42, 84 and 168 with the step number hidden. It never trained on a mixture of solvers.</p>
          <p>We used three matched random draws on each test maze. A single-solver row averages three fits (9,000 decisions). A two-solver row averages six ordered pairs (18,000 decisions). We kept all repeats of each maze together when resampling. The primary comparison of 16 × 21 against 8 × 42 with one solver improved the mean but missed the requirement to improve all three fits.</p>
          <p>These are results on a previously examined benchmark. The earlier study below used different readers and draws. W1 uses the original EBR weights. It contains no C8 scores.</p>
        </details>
      </div>
      <aside>
        <div class="eyebrow">Adding a second solver at 8 × 42</div>
        <div class="number">{c["change_pp"]:+.2f} <span>points</span></div>
        <p>Replacing four of eight attempts with an independent EBR raised exact accuracy from <b>{rates['w8d42']['percent']['local'][0]:.2f}%</b> to <b>{rates['mix_w8d42']['percent']['local'][0]:.2f}%</b>. Both used 336 solver steps and the same reader.</p>
        <p class="small">The highest exact score in this sweep, <b>{rates['mix_w32d42']['percent']['local'][0]:.2f}%</b>, used two solvers and 32 attempts of 42 steps. That cost four times as many solver steps.</p>
        <h3>Can the reader use shorter attempts?</h3>
        <p>With two solvers at 16 × 21, at least one valid shortest route appeared in <b>{short['percent']['available'][1]:.2f}%</b> of cases. The reader returned one in <b>{short['percent']['local'][1]:.2f}%</b>.</p>
        <p class="small">That leaves {missed:,} missed opportunities in {short['n']:,} decisions. Training the reader on attempts from both solvers could help. We have yet to test it.</p>
        <a class="nextlink" href="#next">Training status and scaling details →</a>
      </aside>
    </div>"""
