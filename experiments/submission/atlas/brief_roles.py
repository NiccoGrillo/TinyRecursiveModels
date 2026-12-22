"""C7 is an exploratory, original-data correction test on the Runs & plans tab."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import mean


SEEDS = [17, 53, 107]
LABELS = {'base':'Unchanged', 'targeted':'Targeted', 'shuffled':'Shuffled', 'ordinary':'Equal weight'}


def _check(ok, message):
    if not ok:
        raise ValueError('C7 notebook verification failed. ' + message)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(path):
    return {name: digest for digest,name in (s.split() for s in path.read_text().splitlines())}


def _verify(folder, raw):
    d = json.loads(raw)
    run = d['deployment']
    parent = run['parent']
    jobs = json.loads((folder/'c7.json').read_text())['jobs']
    by_id = {j['id']:j for j in jobs}
    _check(len(by_id) == len(jobs), 'duplicate job')
    def job(job_id, arm, version, step):
        row = by_id.get(job_id)
        _check(row and job_id.isdigit() and row['arm'] == arm and row['version'] == version
               and row['state'] == 'COMPLETED' and row['verified'] is True and row['exit'] == '0:0'
               and row['target'] == row['step'] == step
               and row['code'] == _sha(folder/(version+'.sha256')), 'invalid '+arm+' receipt or source')
        return row

    ev = job(run['job'],'evaluation','roleeval1',3)
    _check(ev['aggregate'] == hashlib.sha256(raw).hexdigest() and run['code'] == ev['code'],
           'evaluation digest')
    fit = job(parent['job'],'roles','roles1',2400)
    _check(ev['parents'] == fit['id'] and parent['step'] == 2400 and parent['code'] == fit['code']
           and _manifest(folder/'roleeval1.sha256')['roles.sha256'] == fit['code'], 'training parent')
    teachers = fit['parents'].split(':')
    _check(len(teachers) == 4, 'missing teacher')
    fold_code = _manifest(folder/'roles1.sha256')['fold1.sha256']
    for i,seed in enumerate((701,709,719,727)):
        teacher = job(teachers[i],'fold'+str(i),'fold1',50000)
        _check(teacher['parents'] == str(seed) and teacher['code'] == fold_code,'teacher identity')

    score = folder/'score.json'
    _check(_sha(score) == _manifest(folder/'score_receipts.sha256')['aggregate.json'], 'A3 digest')
    a3 = json.loads(score.read_text())['deployment']
    _check(all(run[k] == a3[k] for k in ('test','train','training_sha'))
           and d['seeds'] == [v['seed'] for v in run['fits']] == [v['seed'] for v in d['details']] == SEEDS
           and [f['seed'] for f in a3['fits']] == SEEDS and d['task'] == 'Maze-Hard' and d['stage'] == 'C7' and d['layouts'] == 1000
           and d['starts'] == 8 and d['depth'] == 42 and d['total_steps'] == 336
           and d['protected_slots'] == 4 and d['tested'] == 'targeted'
           and d['primary'] == 'returned exact' and d['draws'] == 50000
           and set(d['policies']) == set(run['policies']) == set(LABELS)
           and run['selector'] == 'local' and 'GH200' in run['environment']['gpu'], 'solver seeds or protocol')
    for f,ref in zip(run['fits'],a3['fits']):
        t = f['timing']
        _check(all(f[k] == ref[k] for k in ('job','seed','solver','status'))
               and f['local'] == ref['readers']['local'] and t['seed'] == f['seed']
               and t['batch'] == 16 and t['per_policy_steps'] == 336 and t['serial_depth'] == 84
               and all(t['probes'][k] for k in ('canonical_noise','inactive','live_replay','first_four')),
               'frozen solver, reader or replay')
    for name,p in d['policies'].items():
        times = [f['timing']['live'][name]['ms_per_layout']['total'] for f in run['fits']]
        _check(times == d['timing'][name]['by_seed'] and min(times)>0 and
               abs(mean(times)-d['timing'][name]['ms_per_maze']) < 1e-8, 'timing')
        for metric in ('exact','strict'):
            row = p[metric]
            for key in ('returned','available'):
                r = row[key]
                _check(r['n'] == 3000 and r['n_by_seed'] == [1000]*3
                       and len(r['counts_by_seed']) == 3 and r['correct'] == sum(r['counts_by_seed'])
                       and abs(r['percent'] - r['correct']/30) < 1e-8, 'metric denominator')
            _check(row['reader_misses'] == row['available']['correct'] - row['returned']['correct'] >= 0,
                   'reader misses')
    for name in ('base','ordinary','shuffled'):
        comparison = d['comparisons'][name]
        for metric in ('exact','strict'):
            for key in ('returned','available'):
                delta = comparison['metrics'][metric][key]
                x,y = (d['policies'][arm][metric][key] for arm in ('targeted',name))
                changes = [a-b for a,b in zip(x['counts_by_seed'],y['counts_by_seed'])]
                _check(delta['gains']-delta['losses'] == delta['net'] == sum(changes)
                       and abs(delta['change_pp'] - sum(changes)/30) < 1e-8
                       and delta['by_seed_pp'] == [v/10 for v in changes], 'paired differences')
        ret = comparison['metrics']['exact']['returned']
        _check(not comparison['passes'] and min(ret['by_seed_pp']) <= 0
               and ret['paired_ci95_pp'][0] <= 0 <= ret['paired_ci95_pp'][1], 'review interpretation')
    primary = d['comparisons']['base']['metrics']
    _check(d['passes'] is False and primary['exact']['available']['gains'] == 0
           and primary['strict']['available']['gains'] == 0
           and d['comparisons']['ordinary']['metrics']['exact']['returned']['net'] == 0,
           'review conclusion')
    return d, datetime.fromisoformat(ev['end']).strftime('%d %b %Y')


def _overlap(folder, roles):
    path = folder/'roles_overlap.json'
    if not path.is_file():
        return ''
    _check(_sha(path)=='c149c5c2c834f8628d592a289b1b354ecba3b140ec057e261b3afe0cec7a3136', 'change audit digest')
    raw = json.loads(path.read_text())
    mix = json.loads((folder/'mix.json').read_text())
    for name,file,data in [('c7eval','roles.json',roles),('mix','mix.json',mix)]:
        _check([name,data['deployment']['job'],_sha(folder/file)] in raw['sources'],
               'change audit sources')
    _check(raw['matched_baseline'] and raw['exploratory'], 'change audit design')
    t, m = (raw['totals'][k] for k in ('targeted','two_solvers'))
    x, y = t['exact'], m['exact']
    comp = mix['contrasts']['mix_vs_split']
    _check(y['original_eight_missed']==2*x['original_eight_missed']
           and x['original_eight_missed']==3000-roles['policies']['base']['exact']['available']['correct']
           and x['gained']==roles['comparisons']['base']['metrics']['exact']['available']['gains']
           and y['gained']==comp['available']['exact']['gains']
           and y['lost']==comp['available']['exact']['losses']
           and y['gained_returned']==comp['local']['exact']['gains_from_unavailable'], 'change audit counts')
    return f"""<details class="fold"><summary>Why did C7 change so few answers?</summary>
      <p>We compared saved grids after scoring. All eight starting draws and the original predictions
      matched between studies. C7 changed the energy of all {t['slots']:,} steered attempts but changed
      only {t['slots_changed']} complete grids ({100*t['slots_changed']/t['slots']:.2f}%).
      In {t['returned_changed_identical_grids']} of the {t['returned_changed']} cases where the returned
      grid changed, all eight proposed grids were identical to the original set. The reader also sees energy.</p>
      <p>Focus on the {x['original_eight_missed']} cases where none of the original eight attempts
      found the reference. C7 proposed at least one previously unseen grid in {x['new_grid_after_eight_missed']}
      cases. None matched the reference. Replacing four attempts with a different trained EBR offered two
      possible partner models per case, giving {y['original_eight_missed']} comparisons on those same misses.
      The reference appeared in {y['gained']} and the reader returned it in {y['gained_returned']}.</p>
      <p>Across all {m['panels']:,} paired decisions the ensemble also lost {y['lost']} previously available
      references. This follow-up uses the same public mazes with overlapping comparisons. It shows where the
      methods differed. It cannot explain why the learned adjustment rarely changed a grid.</p>
    </details>"""


def roles(root: Path) -> str:
    """Optional disclosure. No partial scores or implicit pending-to-completed transition."""
    directory = Path(root)/'experiments/normalized/evidence'
    path = directory/'roles.json'
    if not path.exists():
        return ''
    d,date = _verify(directory,path.read_bytes())
    rows, pairs = [], []
    for key,label in LABELS.items():
        ex = d['policies'][key]['exact']
        st = d['policies'][key]['strict']
        rows.append(f"""<tr><th scope="row">{label}</th>
          <td><strong>{ex['returned']['percent']:.2f}%</strong></td><td>{ex['available']['percent']:.2f}%</td>
          <td>{ex['reader_misses']}</td><td>{st['returned']['percent']:.2f}%</td>
          <td>{st['available']['percent']:.2f}%</td><td>{d['timing'][key]['ms_per_maze']:.2f}</td></tr>""")
        if key == 'targeted':
            continue
        r = d['comparisons'][key]['metrics']['exact']['returned']
        ci = ' to '.join(f'{v:+.2f}' for v in r['paired_ci95_pp'])
        seeds = ' / '.join(f'{v:+.1f}' for v in r['by_seed_pp'])
        pairs.append(f"""<tr><th scope="row">{label}</th><td>{r['gains']}</td><td>{r['losses']}</td>
          <td>{r['change_pp']:+.2f}</td><td>{ci}</td><td>{seeds}</td></tr>""")
    baseline = d['comparisons']['base']['metrics']
    exact = baseline['exact']['returned']
    strict = baseline['strict']['returned']
    return f"""<details class="fold" id="c7-results">
      <summary>C7 results · {date} · Prioritizing missed answers showed no clear advantage</summary>
      <p>Against eight unchanged attempts, the targeted correction gained <b>{exact['gains']} exact matches</b>
      and lost <b>{exact['losses']}</b> across 3,000 decisions. It tied ordinary training.
      No maze gained a previously unavailable reference answer or strict solution.
      The reader’s choices changed even when the original attempts already included the answer.</p>
      <p>We used the original 1,000 Maze-Hard training mazes. For 2,400 updates, <b>targeted</b> training gave
      eight times the weight to mazes where four attempts missed the reference. <b>Shuffled</b> reassigned
      those weights at random within each batch. <b>Equal weight</b> treated every maze alike. Each correction
      steered only the last four attempts, using their own predictions. We kept the solver, noise and local reader fixed within each comparison.</p>
      <div class="scroll" tabindex="0" role="region" aria-label="C7 returned answers and availability">
        <table class="wide"><thead><tr><th>Correction</th><th>Exact returned</th><th>Exact available</th>
          <th>Exact misses</th><th>Strict returned</th><th>Strict available</th><th>ms / maze</th></tr></thead>
          <tbody>{''.join(rows)}</tbody></table>
      </div>
      <p class="caption">Exact requires the supplied grid. Strict accepts any shortest route with all other cells intact.
      Available means at least one of eight attempts qualified. Misses count available reference answers the reader skipped.
      Each method used 8 × 42 = 336 solver steps in two sequential groups (depth 84). GH200 times include selection at batch 16.</p>
      {_overlap(directory,d)}
      <details class="fold"><summary>What changed inside the solver?</summary>
        <p>Four auxiliary EBR models each trained for 50,000 updates on 750 of the original 1,000 mazes.
        Each then generated training examples on its 250 omitted mazes, so the correction could learn from realistic errors.
        Those extra models cost 200,000 training updates and stayed out of evaluation.</p>
        <p>We tested each correction on the same three full-data EBR models used for the short restarts.
        The first four attempts ran unchanged. For each of the other four, a 105,750-parameter network read
        the puzzle and that attempt’s predictions at steps 7, 14 and 21. It applied the same learned
        adjustment to the internal state after steps 21 and 35. The last seven steps ran normally.
        It never saw the other attempts at inference. The original local reader chose one final grid.</p>
      </details>
      <details class="fold"><summary>Paired changes in returned exact accuracy</summary>
        <p>Each row subtracts the named comparison from targeted training. Gains and losses count decisions.
        Differences and intervals use percentage points. For strict accuracy versus unchanged, targeted gained
        {strict['gains']} decisions and lost {strict['losses']}.</p>
        <div class="scroll" tabindex="0" role="region" aria-label="C7 paired comparisons">
          <table class="wide"><thead><tr><th>Compared with</th><th>Gains</th><th>Losses</th>
          <th>Change</th><th>95% interval</th><th>Seeds 17 / 53 / 107</th></tr></thead>
          <tbody>{''.join(pairs)}</tbody></table>
        </div>
        <p>We needed a gain for every solver seed and a positive lower bound against all three comparisons.
        The 50,000 resamples kept the three runs together for each of the 1,000 public test mazes.
        These mazes have been examined before. Each correction was trained once and shared across the three solvers.
        Small differences here do not establish equivalence.</p>
      </details>
    </details>"""
