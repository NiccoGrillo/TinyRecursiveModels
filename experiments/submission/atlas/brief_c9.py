"""C9 scoreboard on the original Maze-Hard split. No result from progress alone."""
from datetime import datetime
import json
import math
from statistics import mean

from .brief_c8 import _sha, _manifest, score_board, score_row


SEEDS = [17, 53, 107]
ROWS = dict(original='Original EBR', aa='C9 · 8 from A', bb='C9 · 8 from B',
            mix='C9 · 4 A + 4 B', ensemble='Two trained EBRs')


def check(ok, reason):
    if not ok:
        raise ValueError('C9 notebook verification failed. '+reason)


def verify(folder, raw):
    d = json.loads(raw)
    run = d['deployment']
    jobs = json.loads((folder/'c9.json').read_text())['jobs']
    ids = {j['id']: j for j in jobs}
    check(len(ids)==len(jobs), 'duplicate jobs')

    def complete(job, arm, tag):
        j = ids[job]
        check(j['verified'] is True and not j.get('error') and j['state']=='COMPLETED'
              and j['exit']=='0:0' and j['stage']=='complete' and j['arm']==arm
              and j['tag']==tag and j['code']==_sha((folder/(tag+'.sha256')).read_bytes()),
              'job integrity')
        return j

    ev = complete(run['job'],'score','c9score1')
    check(_sha(raw)==ev['aggregate'] and run['code']==ev['code']
          and ev['sealed']==d['sealed']==_sha((json.dumps(run,indent=2,allow_nan=False)+'\n').encode())
          and run['fit_code']==_manifest(folder/'c9score1.sha256')['fit.txt']
          and ev['parents']==':'.join(x['job'] for x in run['fits']), 'scoring receipts')
    for f, arm in zip(run['fits'], ('split17','split53','split107','tied17'), strict=True):
        j = complete(f['job'],arm,'c9fit1')
        check(f['arm']==arm and j['step']==j['checkpoint_step']==50000 and j['identity']['rows']==64
              and j['identity']['schedule']=='native' and j['weights']==f['solver']
              and j['code']==run['fit_code'] and j['final_roles']==f['roles']
              and (f['roles']['a']!=f['roles']['b'])==arm.startswith('split')
              and j['parameters']==f['parameters'] and f['parameters']['native']==1773064
              and f['parameters']['total']==(2297352 if arm.startswith('split') else 1773064),
              'training receipt')
    a3 = json.loads((folder/'score.json').read_text())['deployment']
    c8 = json.loads((folder/'c8_results.json').read_text())
    check(run['test']==a3['test'] and run['reader_source']==a3['training_sha']
          and run['previous']==c8['sealed'] and d['matches_mix1_counts']
          and d['first_draw_local']==[884,870,913]
          and c8['first_draw_original']['correct']['local'][0]==d['first_draw_local'][0]
          and c8['original']['correct']==d['by_seed']['17']['original']['correct'], 'matched baseline')
    for seed, a, original in zip(SEEDS,run['anchors'],a3['fits'],strict=True):
        check(a['seed']==seed==original['seed'] and a['reader']==original['readers']['local']
              and all(a['original'][k]==original[k] for k in ('job','solver','seed')), 'reader source')
    check(d['stage']=='C9' and d['task']=='Maze-Hard' and d['layouts']==1000 and d['seeds']==SEEDS
          and d['draws_per_anchor']==3 and d['metrics']==['exact','strict','shortest']
          and d['primary']==['mix_vs_aa','mix_vs_bb','mix_vs_original']
          and d['bootstrap']==dict(draws=50000,rng=2145307,unit='whole layout',level=.95)
          and (run['steps'],run['depth'],run['serial_depth'])==(336,42,84)
          and 'GH200' in run['environment']['gpu'], 'evaluation design')
    verify_rates(d)
    return d, times(run), datetime.fromisoformat(ev['end']).strftime('%d %b %Y')


def verify_rates(d):
    rates, seeds = d['rates'], d['by_seed']
    for name in (*ROWS,'tied'):
        anchor_rows = [seeds[str(s)][name] for s in (SEEDS[:1] if name=='tied' else SEEDS)]
        n = 6000 if name in ('mix','ensemble') else 3000
        for row, count in [(row,n) for row in anchor_rows]+[(rates[name],n*len(anchor_rows))]:
            check(row['n']==count,'denominator')
            for rule in ('local','available','energy','vote'):
                hits = row['correct'][rule]
                check(0<=hits[0]<=hits[1]<=hits[2]<=count
                      and all(x<=a and abs(100*x/count-p)<1e-6 for x,a,p in zip(
                          hits,row['correct']['available'],row['percent'][rule],strict=True)), 'rate or count')
                if row is rates[name]:
                    check(hits==[sum(v['correct'][rule][i] for v in anchor_rows) for i in range(3)],
                          'per-seed counts')
    for rule in ('available','local'):
        ok = []
        for key in d['primary']:
            other = key.removeprefix('mix_vs_')
            c = d['contrasts'][key][rule+'_exact']
            diff = [seeds[str(s)]['mix']['correct'][rule][0] -
                    2*seeds[str(s)][other]['correct'][rule][0] for s in SEEDS]
            lo,hi = c['paired_ci95_pp']
            check(c['gains']-c['losses']==sum(diff) and lo<=c['change_pp']<=hi
                  and abs(sum(diff)/180-c['change_pp'])<1e-6
                  and all(abs(x/60-y)<1e-6 for x,y in zip(diff,c['by_anchor_pp'],strict=True)),
                  'paired gain')
            ok.append(lo>0 and min(diff)>0)
        check(d['gate'][rule+'_exact'] is all(ok), 'decision')
    check(not any(d['gate'].values()) and d['passes'] is False and d['system_passes'] is False
          and d['contrasts']['mix_vs_original']['available_exact']['by_anchor_pp'][2]<0
          and all(min(d['contrasts'][key]['available_exact']['by_anchor_pp'])>0 for key in d['primary'][:2]),
          'review conclusion before publishing changed results')


def times(run):
    cost, seen = {}, set()
    for rec in run['records']:
        name, r, t = rec['name'], rec['repeat'], rec['timing']
        check((name,r) not in seen,'duplicate timing')
        seen.add((name,r))
        if name in ('split_pair','split_mean'):
            check(t is None, 'C8 is a replay')
            continue
        policies = ['aa','ab','ba','bb','original','next','previous']+(['tied'] if name=='17' else [])
        check(t['seed']==int(name) and t['repeat']==r and t['batch']==16 and t['padded']==8
              and rec['policies']==policies and set(t['live'])==set(policies) and t['warmup_seconds']>0
              and t['per_policy_steps']==336 and all(t['probes'][key] for key in
                ('canonical_noise','matched_initial','live_replay','role_halves')), 'deployment')
        for k,entry in t['live'].items():
            ms = entry['ms_per_layout']
            check(entry['layouts']==1000 and entry['batches']==63 and ms['total']>0
                  and math.isclose(ms['total'],ms['generation']+ms['reader']), 'elapsed time')
            group = 'mix' if k in ('ab','ba') else 'ensemble' if k in ('next','previous') else k
            cost.setdefault(group,[]).append(ms['total'])
    check(seen=={(k,r) for k in ('17','53','107','split_pair','split_mean') for r in range(3)},
          'repeats')
    return {k:mean(values) for k,values in cost.items()}


def energy(d):
    if not d['diagnostic_raw_reproduced'] or any(r['replay_mismatches'] for r in d['deployment']['records']):
        return '<p>Energy comparison withheld because the original choices did not replay exactly.</p>'
    test = d['diagnostic']['mix']
    rates = test['rates']
    rows = []
    for key,label in (('raw','Original energy'),('constant','Constant energy'),('aligned','Equal group means')):
        row = rates[key]
        for i,m in enumerate(d['metrics']):
            c = row['correct'][m]
            check(row['n']==18000 and abs(c/180-row['percent'][m])<1e-6
                  and c<=d['rates']['mix']['correct']['available'][i], 'replay rate')
            original = d['rates']['mix']['correct']['local'][i]
            if key=='raw':
                check(c==original, 'reader replay')
            else:
                delta = test['contrasts'][key+'_vs_raw'][m]
                check(c-original==delta['gains']-delta['losses']
                      and abs((c-original)/180-delta['change_pp'])<1e-6, 'replay contrast')
        rows.append(f"""<tr><th scope="row">{label}</th><td>{row['percent']['exact']:.2f}%</td>
          <td>{row['percent']['strict']:.2f}%</td></tr>""")
    effect = test['contrasts']['aligned_vs_raw']['exact']
    check(effect['by_anchor_pp'][2]<0<min(effect['by_anchor_pp'][:2]),'alignment direction')
    return f"""<details class="fold" id="c9-energy"><summary>Can the reader use both roles better?</summary>
      <p>We replayed the same 18,000 mixed C9 decisions. The reader uses each grid’s energy, a score from the solver. We tried setting every energy to 600, then separately shifting each role’s four values to the same mean for that maze while keeping differences within each group.</p>
      <div class="scroll"><table><thead><tr><th>Reader input</th><th>Exact returned</th><th>Strict returned</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>
      <p>Equalizing the means recovered {effect['gains']} references and displaced {effect['losses']}. The exact gain was {effect['change_pp']:+.2f} points overall but negative for seed 107. These are secondary tests. The main table keeps the original scores.</p>
    </details>"""


def seed_table(d):
    rows = []
    for seed in SEEDS:
        fit = d['by_seed'][str(seed)]
        values = [fit[k]['percent']['available'][0] for k in ('original','aa','bb','mix')]
        values.extend(fit[k]['percent']['local'][0] for k in ('original','mix'))
        cells = ''.join(f'<td>{x:.2f}%</td>' for x in values)
        rows.append(f'<tr><th scope="row">{seed}</th>{cells}</tr>')
    c = d['contrasts']['mix_vs_original']
    found, chosen = (c[key]['paired_ci95_pp'] for key in ('available_exact','local_exact'))
    return f"""<details class="fold" id="c9-seeds"><summary>Why did C9 miss the target? Results by training seed</summary>
      <p>We required mixed C9 to find more references than A alone, B alone and the original EBR for every seed, with a positive lower 95% bound for each pooled comparison. The full system had to do the same for exact answers returned.</p>
      <div class="scroll" tabindex="0" role="region" aria-label="C9 exact scores by training seed">
      <table class="wide"><thead><tr><th>Seed</th><th>EBR found</th><th>A found</th><th>B found</th><th>Mix found</th><th>EBR returned</th><th>Mix returned</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>
      <p>Mixing beat both roles alone on every seed for finding the reference. At seed 107 the original EBR still found more. Against that baseline, the pooled 95% intervals in points were {found[0]:+.2f} to {found[1]:+.2f} for finding and {chosen[0]:+.2f} to {chosen[1]:+.2f} for returning the reference. We resampled whole mazes 50,000 times, keeping all fits and draws together.</p>
    </details>"""


def repeat_audit(folder, d):
    path = folder/'c9_audit.json'
    if not path.is_file():
        return ''
    audit = json.loads(path.read_text())
    job = next(j for j in json.loads((folder/'c9.json').read_text())['jobs']
               if j['id']==d['deployment']['job'])
    check(audit['exploratory'] and audit['job']==job['id'] and
          audit['aggregate']==job['aggregate'] and audit['receipts']==job['receipts'],
          'repeat audit provenance')
    rows = []
    for seed in SEEDS:
        row = audit['by_seed'][str(seed)]
        study = d['by_seed'][str(seed)]
        check(row['mixed_returns'][0]==study['mix']['correct']['local'], 'raw selections')
        rates = row['persistence']['exact']
        shares = []
        for role in ('A','B'):
            x = rates[role+'_only']
            check(0<x['fresh_comparisons']==4*x['events']
                  and all(0<=v<=x['fresh_comparisons'] for v in x['successes'].values()),
                  'fresh groups')
            shares.extend(100*x['successes'][r]/x['fresh_comparisons'] for r in ('A','B'))
        check(shares[0]>shares[1] and shares[2]<shares[3], 'recurring roles')
        cells = ''.join(f'<td>{x:.1f}%</td>' for x in shares)
        rows.append(f'<tr><th scope="row">{seed}</th>{cells}</tr>')
    error = audit['by_seed']['17']['damage']['mix']
    hits = d['rates']['mix']['correct']['local']
    check(error['picked_damaged']==hits[2]-hits[1]==error['one_cell_only']
          ==error['goal_to_blank']+error['goal_to_wall'], 'goal edits')
    return f"""<details class="fold" id="c9-repeat"><summary>Does the same role win again on the same maze?</summary>
      <p>We gave A and B the same four starts. When just one role found the reference, we repeated the comparison on that maze with four groups of starts from the other two draws. Each percentage counts fresh groups where the role found the reference. No reader was involved.</p>
      <div class="scroll" tabindex="0" role="region" aria-label="C9 fresh starts">
      <table class="wide"><thead><tr><th rowspan="2">Seed</th><th colspan="2">Only A succeeded initially</th><th colspan="2">Only B succeeded initially</th></tr><tr><th>A again</th><th>B</th><th>A</th><th>B again</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>
      <p>Each role kept an advantage on its own subset across all three fits. The same 1,000 layouts recur. This supports differences in which mazes the roles solve. It leaves open how they reason.</p>
      <p><b>What went wrong with seed 17?</b> Of the 6,000 mixed decisions for that seed, {error['picked_damaged']} returned a shortest path but overwrote the goal cell. A fully valid alternative was available in {error['strict_also_available']} of them. These checks use the saved predictions and never enter the solver.</p>
    </details>"""


def result(root):
    folder = root/'experiments/normalized/evidence'
    path = folder/'c9_results.json'
    if not path.is_file():
        return ''
    d, ms, date = verify(folder,path.read_bytes())
    board = score_board(score_row('c9-'+k,label,d['rates'][k],ms[k],k=='mix') for k,label in ROWS.items())
    delta = d['contrasts']['mix_vs_original']
    first, single = d['first_draw_local'][0]/10, d['by_seed']['17']['original']['percent']['local'][0]
    overall = d['rates']['original']['percent']['local'][0]
    tied = d['rates']['tied']['percent']['local'][0]
    return f"""<div class="latest" id="c9-results">
    <div class="eyebrow">Maze-Hard &nbsp;/&nbsp; C9 · Three training seeds · {date}</div>
    <h1>Can two learned roles match two solvers?</h1>
    <p class="lead">C9 gives one Energy-Based Reasoner (EBR) two sets of weights, A and B, for combining features at every step. Most weights stay shared. We compared eight attempts from one role, four from each, and four each from two independently trained EBRs.</p>
    <div class="columns"><div>
      <div class="byline"><h2>Eight attempts of 42 steps</h2><span class="muted">Open a row for retrieval and timing</span></div>
      <p class="small"><b>Found</b> counts decisions where any attempt succeeded. <b>Returned</b> scores the one grid chosen by the frozen local reader. Strict accepts any shortest route preserving all other cells. The original C9 test required the exact reference.</p>
      {board}
      <p class="caption">Every row uses 336 solver steps on the same 1,000 public test mazes. Original EBR is our reproduction with a learned reader. Two trained EBRs double solver storage and training.</p>
    </div><aside>
      <div class="eyebrow warm">Exact returns vs original EBR</div>
      <div class="number">{delta['local_exact']['change_pp']:+.2f} <span>points</span></div>
      <p>Mixed C9 found the reference {delta['available_exact']['change_pp']:.2f} points more often on average, but the reader returned it less often on every seed.</p>
      <p class="small"><b>C9 missed both targets.</b> Mixing helped relative to either role alone, but the generation gain over the original EBR did not hold across all three seeds.</p>
    </aside></div>
    {seed_table(d)}
    {repeat_audit(folder, d)}
    {energy(d)}
    <details class="fold" id="c9-baselines"><summary>Why does the original EBR score change between tables?</summary>
      <p>The seed comparisons here use eight attempts of 42 steps. The first draw for seed 17 reproduced the earlier reader’s {first:.1f}% exact score. Averaging three noise draws for that same model gave {single:.2f}% in C8. The C9 baseline repeats those decisions and adds seeds 53 and 107, giving {overall:.2f}%.</p>
      <p>W1 below used the same original solver weights with new noise and newly trained readers. They also saw 21-step grids during training and received no step number. The published EBR rows farther down use 336 steps per attempt and no learned reader.</p>
    </details>
    <details class="fold" id="c9-setup"><summary>What changed after C8? Training, controls and time</summary>
      <p>We trained from scratch on the original 1,000 training mazes for 50,000 updates. C8 offered the same maze to both roles and synchronized stops. C9 restored 64 independent rows, separate stops and ordinary supervision. Each role has its own attention and feed-forward output matrices in both blocks. C9 stores 2.30 million parameters and uses 1.77 million per attempt. A seed 17 control that shared all weights returned {tied:.2f}% exact.</p>
      <p>Each original EBR supplied ten checkpoints to train its local reader for 9,600 updates on 800 training mazes. That reader ranked every method for its seed, which may favor the original solver. Each seed used three noise draws with matched starts. Mixed C9 averages both role orders. The ensemble averages both partners for each first solver.</p>
      <p>We evaluated final moving-average weights. Times include generation and selection on one GH200 after warmup, with batches of 16 including padding. Two successive groups of four give 84 sequential steps. These public mazes have been examined repeatedly.</p>
    </details></div>"""
