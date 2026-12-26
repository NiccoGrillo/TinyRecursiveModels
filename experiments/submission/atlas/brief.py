"""Portable short notebook. Rebuild alongside the detailed technical archive."""
from datetime import datetime
from html import escape
import json
from pathlib import Path
from statistics import mean

from .papers_ef import papers
from .brief_mix import matched
from .brief_roles import roles
from .brief_c8 import result as c8_result
from .brief_c9 import result as c9_result
from . import brief_c10
from .brief_width import latest_board, width_result

HERE = Path(__file__).resolve().parent
ARCHIVE = 'Parallel-Hypotheses-Archive.html'
SEEDS = [17, 53, 107]
LAST_PRE_BREAK_CHECK = '2026-12-23 13:52:38'
METHODS = {
    'local': ('Long restarts + local reader', 'A learned filter inspects a 3 × 3 patch around each cell. It pools those features over the whole maze and ranks each complete grid.'),
    'full': ('Multiscale reader', 'This reader can combine several spatial scales, up to 7 × 7 patches, with additional spatial layers. We matched its projection work to the local reader.'),
    'scalar': ('Counts reader', 'A small network sees how often each input symbol changes into each output symbol. It cannot see where those changes happen.'),
    'vote': ('Whole-grid vote', 'Choose the complete grid that occurs most often among all 24 outputs. Break ties with lower solver energy. Repeated answers from one attempt can vote several times.'),
    'energy': ('Lowest energy', 'Use the solver’s own scalar ranking. Pick the lowest-energy grid across all eight starts and all three readouts. This rule requires no reader training.'),
    'sample_0': ('First attempt', 'Score the first of five independent draws. A separate single-start deployment supplies the time.'),
    'minimum_energy_5': ('Best energy of five', 'Use the solver’s own energy to choose one of five final grids. Only that choice earns credit.'),
}


def load(root, folder, name):
    return json.loads((root / 'experiments' / folder / 'evidence' / (name + '.json')).read_text())


def archive(path, label):
    return f'<a href="{ARCHIVE}#{path}">{label} <span aria-hidden="true">↗</span></a>'


def interval(pair, digits=2):
    return ' to '.join(f'{v:+.{digits}f}'.replace('-', '−') for v in pair)


def require(ok, message):
    if not ok:
        raise ValueError('Short notebook consistency check failed. ' + message)


def score_row(key, title, note, values, steps, timing='—', featured=False):
    """Use a native disclosure so all row details work offline without scripts."""
    starts, depth = steps
    cells = ''.join(f'<span class="{metric}">{values[metric]}</span>'
                    for metric in ('exact', 'strict', 'shortest'))
    return f'''<details class="score{' featured' if featured else ''}" id="row-{key}">
      <summary class="line"><span class="method">{title}</span>{cells}
        <span class="effort">{starts} × {depth}</span><span class="effort">{starts*depth:,}</span>
        <span class="latency">{timing}</span></summary>
      <div class="expanded">{note}</div></details>'''


def scoreboard(a2, a3, selector):
    require(a2['seeds'] == a3['seeds'] == SEEDS and a3['layouts'] == 1000 and
            a3['readings'] == [42, 84, 168], 'unexpected test protocol')
    rows = {r['id']: r for r in a2['rows'] + a3['rows']}
    trained = selector['fits']
    paper = {p['id']: p for p in papers() if p['task'] == 'Maze' and p['model'] == 'EBR'}
    out = []
    for group, ids in (
        ('Long restarts · one EBR · 24 grids saved at steps 42, 84 and 168', ('local', 'full', 'scalar', 'vote', 'energy')),
        ('Our EBR reproduction · final predictions only', ('sample_0', 'minimum_energy_5')),
        ('Published EBR · Table D.1', ('paper-1', 'paper-5')),
    ):
        out.append(f'<h3 class="group">{group}</h3>')
        for key in ids:
            if key.startswith('paper'):
                n = int(key[-1])
                p = paper[f'ebr-maze-exact-{n}x16']
                path = paper[f'ebr-maze-path-{n}x16']
                values = dict(exact=p['score'], strict='—', shortest=path['score'])
                note = f'''<p>{escape(p["inference"])} {escape(p["train"])} {escape(p["schedule"])}</p>
                  <p>{escape(p["test"])} The authors report no separate strict score or comparable per-maze latency.
                  <a href="{escape(p['url'])}#A4">Paper, Table D.1 ↗</a></p>'''
                out.append(score_row(key, METHODS[ids_to_policy(n)][0], note, values, (n, 336)))
                continue
            r = rows[key]
            require(r['n'] == 1000 and r['total_steps'] == r['starts'] * r['depth'] and
                    [s['seed'] for s in r['by_seed']] == SEEDS, 'incorrect row or seed order')
            title, desc = METHODS[key]
            metrics = ('exact', 'strict', 'shortest')
            for metric in metrics:
                counts = [s['counts'][metric] for s in r['by_seed']]
                require(abs(sum(counts)/30-r['mean'][metric]) < 1e-8, 'seed counts disagree')
            values = {k: f"{r['mean'][k]:.2f}%" for k in metrics}
            note = f'<p>{desc}</p>'
            if key in a3['ids']:
                fit = [f for f in trained if f['kind'] == key]
                if fit:
                    require([f['seed'] for f in fit] == SEEDS, 'missing reader fits')
                    note += (f'<p>{fit[0]["parameters"]:,} learned parameters. We trained a reader for each solver '
                             'for 9,600 updates using whole-grid matches on 800 training mazes. '
                             'It also sees the solver’s energy and the step number. Duplicate grids compete once.</p>')
                times = [d['timing'] for d in a3['deployment']['fits']]
                if key == 'full':
                    ms = mean(t['full_end_to_end']['ms'] for t in times)
                else:
                    ms = mean(t['additive_ms'][key] for t in times)
                estimated = key != 'full'
                batch = 16
                require(r['starts'] == 8 and r['depth'] == 168 and r['candidates'] == 24,
                        'incorrect proposal count')
            else:
                ms, estimated, batch = r['mean']['ms'], False, a2['settings']['batch']
                note += '<p>Three independent runs used the released fast recipe. Only the final moving-average weights at 50,000 updates enter evaluation.</p>'
            clock = f'{ms:.2f}' + ('*' if estimated else '')
            note += (f'<p>GH200 · batch {batch:,} · {r["starts"]} × {r["depth"]} steps '
                     f'= {r["total_steps"]:,} total · {clock} ms per maze.</p>')
            seed_rows = ''.join(f'<tr><th scope="row">{s["seed"]}</th>' +
                                ''.join(f'<td>{s["counts"][k]:,}</td>' for k in metrics) + '</tr>'
                                for s in r['by_seed'])
            note += f'''<table><caption>Correct mazes out of 1,000 per training seed</caption>
              <thead><tr><th>Seed</th><th>Exact</th><th>Strict</th><th>Shortest</th></tr></thead>
              <tbody>{seed_rows}</tbody></table>'''
            out.append(score_row(key, title, note, values, (r['starts'], r['depth']), clock, key == 'local'))
    return ''.join(out)


def ids_to_policy(n):
    return {1: 'sample_0', 5: 'minimum_energy_5'}[n]


def mixture(public, a3, opportunity):
    """Build every combination once. Switching needs no data access or recomputation."""
    out = []
    for metric, label in [('exact', 'exact match'), ('strict', 'strict solution')]:
        flags = public['metrics'][metric]
        totals = opportunity['opportunity'][metric]['by_time']
        require(sum(flags['available_at_42_by_prefix']['8']) == totals[0] and
                sum(flags['available_all']) == totals[-1] == a3['metrics'][metric]['available'],
                'replayed availability disagrees with scored bank')
        for mix in ('4+4', '7+1'):
            s = flags['split_at_42'][mix]
            require(s['ordered_pairs'] == 6 and s['paired_decisions'] == 6000 and
                    s['base_hits'] == totals[0] and s['total'] == 3000 and
                    abs(s['split_pct'] - s['base_pct'] - s['net_pp']) < 1e-8 and
                    abs((s['gains'] - s['losses'])/60 - s['net_pp']) < 1e-8,
                    'mixed-solver arithmetic disagrees')
            n = int(mix[0])
            def strip(count):
                return ''.join(f'<i class="slot {k}">{k}</i>' for k in 'A'*count + 'B'*(8-count))
            hidden = '' if metric == 'exact' and mix == '4+4' else ' hidden'
            out.append(f'''<div data-mix="{mix}" data-metric="{metric}"{hidden}>
              <p class="eyebrow">At least one {label} in eight attempts</p>
              <div class="strip"><span>One solver</span><div>{strip(8)}</div><strong>{s["base_pct"]:.2f}%</strong></div>
              <div class="strip"><span>Two solvers</span><div>{strip(n)}</div><strong>{s["split_pct"]:.2f}%</strong></div>
              <div class="delta"><b>{s["net_pp"]:+.2f} points</b><span>95% paired interval<br>{interval(s["ci95_pp"])} points</span></div>
              <p>Across 6,000 paired decisions, the mix supplied a missing answer {s["gains"]} times and lost one {s["losses"]} times.</p>
              <p class="muted">Averaging over every way to choose the slots gives {s["all_subsets_pct"]:.2f}% availability.</p>
            </div>''')
    return ''.join(out)


def correction(c6, replay):
    require(c6['verified'] and c6['split'] == 'dev' and c6['layouts'] == 65536 and
            c6['seed'] == 17 and not c6['decision']['development_screen_passed'],
            'C6 interpretation needs review')
    methods, bank = c6['methods'], c6['bank']
    rows = []
    for k, label in [('release','Original EBR'), ('full','C6 with peers'),
                     ('private','Private correction'), ('ungated','Peers, always on')]:
        d, t = methods[k], c6['timing'][k]
        rescues = d['conditional_worker']['hits']
        require(d['conditional_worker']['n'] == 272 and
                d['available']['hits'] == 65264 + rescues and
                d['returned']['hits'] == d['available']['hits'] - d['reader_miss']['hits'] and
                t['total_solver_steps'] == 336, 'C6 counts disagree')
        rows.append(f'''<tr><th scope="row">{label}</th><td>{rescues}</td>
          <td>{d["reader_miss"]["hits"]}</td><td>{d["returned"]["hits"]:,}</td>
          <td>{d["returned"]["pct"]:.3f}%</td><td>{d["exact"]["pct"]:.3f}%</td>
          <td>{t["measured_depth"]}</td><td>{t["ms_per_layout"]:.2f}</td></tr>''')
    x = replay['missed_transitions']
    a, b = x['both_wrong']
    g, l = x['gained'], x['lost']
    matrix = [a + [g[0][1]], b + [g[1][1]], l[1] + [x['both_right'][1][1]]]
    for k, totals in [('release', list(map(sum, matrix))), ('private', list(map(sum, zip(*matrix))))]:
        d = replay['methods'][k]['missed']
        require(totals == [d['repeat_invalid'], d['new_invalid'], d['new_valid']]
                and sum(totals) == 272, 'inconsistent duplicate table')
    names = ('Repeat error', 'Other error', 'Valid route')
    cells = ''.join(f'<tr><th scope="row">{names[i]}</th>' +
                    ''.join(f'<td>{v}</td>' for v in row) + f'<td>{sum(row)}</td></tr>'
                    for i, row in enumerate(matrix))
    cells += '<tr><th scope="row">Total</th>' + ''.join(f'<td>{v}</td>' for v in totals) + '<td>272</td></tr>'
    direct = c6['contrasts']['release']['conditional_worker']
    return dict(C6ROWS=''.join(rows), MATRIX=cells,
                SCREEN=f'{bank["rows"]:,}', RETAIN=f'{bank["retained"]:,}',
                MISSES=f'{bank["misses"]:,}', COVERED=f'{bank["covered"]:,}',
                C6CI=interval(direct['ci95_pp']), GAINS=str(direct['gains']), LOSSES=str(direct['losses']),
                REPAIRED=str(g[0][1]), REGRESSED=str(l[1][0]),
                NETREPEAT=str(g[0][1] - l[1][0]), OTHERLOSS=str(l[1][1] - g[1][1]),
                NETRETURN=str(methods['private']['returned']['hits'] - methods['release']['returned']['hits']))


def protection_example():
    body = []
    for steps,n in (('1–7',8),('8–21',5),('22–42',6)):
        cells = '<i class="slot A">E</i>'*n + '<i class="slot B">G</i>'*(8-n)
        body.append(f'<div class="attempt"><strong>Steps {steps}</strong><div class="lanes">{cells}</div>'
                    f'<span>{n} original · {8-n} modified</span></div>')
    return ('<div class="attempts"><p class="caption">Illustration · One column per attempt. '
            'E uses the original EBR update. G uses the learned change.</p>' + ''.join(body) + '</div>')


C10_PLAN = """<details class="fold" id="c10-plan"><summary>What do the four generator variants learn?</summary>
  <p>A query is a learned vector that tells the generator which modification to propose. <b>Static</b> shares one query across all four modified attempts. <b>Codes</b> gives each attempt its own query. For both, the generator sees the same constant input in place of the maze. The solver always sees the real maze. <b>Board</b> and <b>Slots</b> make the corresponding one-query and four-query generators depend on the current maze. At inference the generator computes a small change to four projections in the solver once per attempt. Each step uses that change and fresh noise.</p>
  <p>The generator adds 46,976 learned weights, 2.65% of EBR’s size. It changes how strongly the attention and feed-forward layers pass on different features. We apply the resulting change inside EBR’s energy function, so the next update can take a different direction. The final grids all receive an energy score from the original EBR.</p>
  <p>EBR trained for 50,000 updates with seed 17 on the original 1,000 training mazes. Each generator gets another 50,000 updates on those mazes. We freeze the solver at ten successive checkpoints from 5,000 to 50,000, training the generator for 5,000 updates at each. Earlier checkpoints make more mistakes to learn from. The training loss rewards each attempt for solving the maze. Complementarity is measured afterwards.</p>
  <p>Only the final solver and generator are deployed. The same local reader trained for 9,600 updates on predictions from those ten EBR checkpoints on 800 training mazes. It chooses one final grid among eight without receiving a route checker. The two groups run successively for 84 sequential steps. Times include selection.</p>
  <p>To check if the generator uses the maze, we give it another maze while the solver still sees the right one. To isolate the effect of mixing queries, we also regroup the same proposals so each group either repeats a query or contains four different ones.</p>
</details>
<details class="fold" id="c10-guard"><summary>How can we protect an attempt that will solve the maze later?</summary>
  <p>The main Slots test leaves four attempts untouched and modifies the other four from step one. In a separate test, all eight start normally. At steps 7 and 21 we protect one more attempt whose hidden state moved least relative to its size. This assumes stability might predict success. We test that assumption against protecting the same number at random.</p>
  """ + protection_example() + """
  <p>In this example, attempt 5 stays ordinary throughout. Attempt 6 switches back at step 21 and keeps its current state. Every attempt still runs to step 42. We replay the original paths to count late successes lost by an intervention and how often that leaves the reader without any solution.</p>
</details>
<details class="fold" id="c10-metrics"><summary>What counts as a gain for C10?</summary>
  <p>On 1,000 public test mazes, the main comparison is <b>Slots against eight original attempts</b>. First we check how often the eight grids include a strict solution, any shortest route with every other cell intact. Then we score how often the reader returns one. We count new successes and lost solutions using the same random draws.</p>
  <p><b>Retrieval when available</b> divides strict returns by the decisions that contained a strict solution. We also compare reader choices on decisions where both methods had a strict solution. Matching the supplied reference exactly is a separate, secondary measure. The earlier C8 and C9 tests used exact match as their main measure.</p>
</details>"""


C11_PLAN = """<details class="fold" id="c11-plan"><summary>What changes in each of the four experiments?</summary>
  <p>Every version sees the maze. <b>Solo</b> learns to solve it on each attempt. <b>Peer</b> also sees where the first four predictions agree and where each differs from the group. <b>Solo Team</b> and <b>Peer Team</b> use the corresponding inputs and change the training objective. Comparing Peer Team with Solo Team isolates access to the first four grids. Comparing Peer Team with Peer tests the objective.</p>
  <p>The generator assigns each new attempt a small change to the solver’s input at each cell. A change can be stronger for one attempt and weaker for another. These changes apply for steps 1–39. The last three steps and the final energy score use the original input. Independent noise remains active. All eight final grids go to the same frozen local reader, which selects one. There is no maze checker in either model.</p>
  <p>In <a href="#benchmark">C10</a> we used a single adjustment across the board per attempt. Its main variant found 13 additional solutions on balance, yet the reader returned 20 fewer across 3,000 decisions with EBR seed 17. C11 can steer different regions separately and respond to actual predictions.</p>
</details>
<details class="fold" id="c11-training"><summary>How do we teach a generator to add useful solutions?</summary>
  <p>We use only the 1,000 original training mazes. Four earlier EBRs trained for 50,000 updates each on 750 mazes. Each supplies attempts for the 250 it never saw. This exposes mistakes that a solver can hide by memorizing the training mazes. Each version trains 105,888 parameters for 8,000 updates on batches of 12, with the same initialization, maze order and noise. The solver and reader stay fixed.</p>
  <p>During training we replay the four new starts twice, once ordinarily and once with guidance. <b>Team</b> keeps half the ordinary loss. Within each batch, the other half gives four times the weight to cases where the first four missed the supplied answer. If a fresh start would have solved one, we encourage the guided version to preserve it. If all eight ordinary attempts missed, we give more credit to promising whole grids and emphasize cells that the first four got wrong.</p>
  <p>The training signal uses a single reference. Other equally short valid routes can count as training errors. We score these as successes in the strict test.</p>
</details>
<details class="fold" id="c11-metrics"><summary>What would count as progress on Maze-Hard?</summary>
  <p>We test on the 1,000 public mazes with three different EBRs trained on all 1,000 training mazes for 50,000 updates. Each uses its own local reader trained for 9,600 updates on predictions from ten checkpoints. Three noise draws per model give 9,000 decisions per method. The paired intervals group all nine decisions for a maze together.</p>
  <p><b>Strict found</b> counts decisions offering at least one shortest route with every other cell intact. <b>Strict returned</b> counts those where the reader selects one. <b>Retrieval</b> divides returned by found. We also count gains, lost sole solutions and successful recoveries when the first four missed.</p>
  <p>The main comparison is <b>Peer Team against eight ordinary starts</b>. Coverage must improve with all three solvers and the lower 95% bound must exceed zero. We require the same for returns to claim a better system. We also replace the first four predictions shown to the generator with another draw on the same maze to test whether it responds to these particular attempts.</p>
  <p>Each decision uses 8 × 42 = 336 solver steps. The two groups run successively, giving 84 sequential steps. We time both groups and the reader on a GH200. An independently trained EBR for the second group gives a separate, more expensive comparison in model weights.</p>
</details>
<details class="fold" id="c11-next"><summary>Which experiment would follow C11?</summary>
  <p><b>First isolate steering.</b> Use the completed C11 comparison to choose what to try. On training mazes, learn to change a stalled attempt. Freeze that component. On separate mazes, restore a prefix from a failed attempt and compare it with an ordinary continuation on the same fresh noise, a random change and equal-cost restarts. At step 21, eight continuations and four 42-step restarts each cost 168 extra steps.</p>
  <p>Measure rescues when all eight originally missed, then count losses on the previously solved groups. This analysis uses hindsight. A live selector would have to act before the outcome is known. A final reader chooses one answer from the resulting set.</p>
  <p><b>If solutions appear but the reader misses them</b>, freeze the generator and train a small adjustment to the reader on a mix of ordinary and guided attempts from the training set. Compare the readers on identical candidates. Count both newly selected routes and good answers displaced.</p>
  <p><b>Before training both together</b>, test whether feedback helps beyond this simpler adjustment. A candidate that looks good now and a trajectory worth steering can be different. The <a href="#benchmark">results</a> measure the first. The step-21 replay below illustrates the second.</p>
</details>"""


def matched_retries(root):
    """Keep the new diagnostic separate from eight-start scores."""
    path = root / 'experiments/normalized/evidence/c9_matched.json'
    if not path.is_file():
        return ''
    data = json.loads(path.read_text())
    a, b = data['one_screen'], data['two_screens']
    require(data['job'] == '9870774' and data['exploratory'] and data['metric'] == 'strict'
            and data['seeds'] == [17, 53, 107] and data['native_misses'] == 360
            and (a['mazes'], a['same'], a['screens_with_target'], a['partners'], a['comparisons'])
                == (97, 74, 720, 704, 1440)
            and (b['mazes'], b['same'], b['screens_with_target'], b['partners'], b['comparisons'])
                == (71, 14, 295, 267, 590)
            and data['all_eight_vs_mixed']['net_pp'] == 1.6444, 'review C9 matched retries')
    return """<details class="fold" id="c9-retries"><summary>26 Dec · After eight failures, how much does a different solver help?</summary>
  <p><b>Maze-Hard · saved C9 controls.</b> We trained three separate EBRs on the same 1,000 training mazes for 50,000 updates each. Each ran three draws of eight attempts at 42 steps on 1,000 public test mazes. In 360 of 9,000 groups, none found a shortest path that left every other cell intact. Those failures span 97 mazes.</p>
  <p>For each failed group, take four fresh starts from each of the two remaining draws. Compare the same solver with each other solver on identical starts and noise. We give both partners equal weight. Each retry costs 168 additional steps and succeeds if any of the four grids passes. No reader chooses an answer here.</p>
  <div class="scroll" tabindex="0" role="region" aria-label="Strict recovery after native failures"><table>
  <thead><tr><th>Original failures</th><th>Same weights</th><th>Different weights</th><th>Gain in points</th></tr></thead>
  <tbody><tr><th scope="row">One group of eight</th><td>74 / 720 · 10.28%</td><td>704 / 1,440 · 48.89%</td><td>+38.61</td></tr>
  <tr><th scope="row">Two groups of eight</th><td>14 / 295 · 4.75%</td><td>267 / 590 · 45.25%</td><td>+40.51</td></tr></tbody></table></div>
  <p>The second row tests only the remaining third draw, on 71 mazes. Rows overlap. The paired 95% intervals for the gains are 30.73 to 47.27 and 31.48 to 50.83 points, resampling whole mazes.</p>
  <p><b>What can run without hindsight?</b> Always use four attempts from each of two EBRs. With the original eight attempts in total, strict availability rose from 96.00% to 97.64% and the local reader’s strict returns rose from 94.86% to 96.13%. A second solver doubles solver training and storage. We want to learn this ability in one solver.</p>
</details>"""


def fit_status(root):
    """Only show a local snapshot. A finished job never implies a scored method."""
    base = root / 'experiments/normalized/evidence'
    width = (base/'width.json').is_file()
    c8 = (base/'c8.json').is_file()
    c9 = (base/'c9.json').is_file()
    c10 = (base/'c10.json').is_file()
    c11 = (base/'c11.json').is_file()
    study = 'c11' if c11 else 'c10' if c10 else 'c9' if c9 else 'c8' if c8 else 'width' if width else 'c7'
    path = base/(study+'.json')
    if not path.is_file():
        return ''
    snapshot = json.loads(path.read_text())
    checked = escape(snapshot['checked'])
    archived = c11 and checked == LAST_PRE_BREAK_CHECK
    rows = []
    labels = {**{f'fold{i}': f'Auxiliary solver {i+1}' for i in range(4)},
              'mix': 'MIX1 · solver mix', 'role': 'Missing answers',
              'roles': 'C7 · corrections', 'evaluation': 'C7 · evaluation',
              'ordinary': 'Ordinary training', 'shuffled': 'Shuffled priorities'}
    if width:
        labels.update({f'seed{s}': f'EBR seed {s}' for s in SEEDS}, score='Joint evaluation')
    stages = {'collect': ('Training predictions','checkpoints'), 'train': ('Reader fit','updates'),
              'bank': ('Test attempts','batches'), 'select': ('Selection','panels'),
              'time': ('Live timing','solvers'), 'grade': ('Grading','draws')}
    if c8 or c9 or c10 or c11:
        if c11:
            labels.update(solo='Solo · maze only', solo_team='Solo Team · maze only',
                          peer='Peer · maze + predictions', peer_team='Peer Team · maze + predictions',
                          score='C11 evaluation')
        elif c10:
            labels.update(static='Static · one query', board='Board · one query + maze',
                          codes='Codes · four queries', slots='Slots · four queries + maze',
                          score='C10 evaluation')
        elif c9:
            labels.update({f'split{s}': f'Two roles · seed {s}' for s in SEEDS},
                          tied17='Shared control · seed 17', score='C9 evaluation')
        else:
            labels.update(tied_mean='Shared · ordinary', tied_pair='Shared · paired',
                          split_mean='Two roles · ordinary', split_pair='Two roles · paired',
                          score='C8 evaluation')
        stages.update(train=('Fitting generator' if c10 or c11 else 'Fitting solver','updates'),
                      predict=('Generating','batches' if c10 or c11 else 'runs'),
                      grade=('Grading','runs'))
    for job in snapshot['jobs']:
        arm = job['arm']
        if c11:
            require(arm in ('solo','solo_team','peer','peer_team','score'), 'unknown C11 arm')
        elif c10:
            require(arm in ('static','board','codes','slots','score'), 'unknown C10 arm')
        title = escape(labels.get(arm, arm.replace('_',' ').capitalize()))
        if arm.startswith('fold') and str(job.get('parents', '')).isdigit():
            title += f' · seed {int(job["parents"])}'
        state = escape(job['state'].capitalize())
        if job['state'] == 'COMPLETED' and job.get('verified') is False:
            state += ' · unverified'
        stage = job.get('stage')
        if study != 'c7' and job['state']=='RUNNING' and stage in stages:
            state = stages[stage][0]
        if study != 'c7' and job['state']=='PENDING' and arm=='score':
            state = 'Queued after fits'
        if job.get('error'):
            state += ' · check records'
        number = escape(job['id'])
        seconds = job['seconds']
        limit = job['minutes']
        target, done, eta = job.get('target'), job.get('step'), job.get('eta_minutes')
        require(job['id'].isdigit() and seconds >= 0 and limit > 0, 'invalid job metadata')
        progress = '—'
        if target and done is not None and (study == 'c7' or stage in stages):
            require(0 <= done <= target, 'invalid progress')
            progress = (f'<progress aria-label="{title}" max="{target}" value="{done}"></progress>'
                        f'{done:,} / {target:,}')
        remaining = f'≈ {eta:.0f} min left' if not archived and eta is not None and job['state'] == 'RUNNING' else '—'
        if progress != '—':
            unit = stages[stage][1] if study != 'c7' else ('solvers' if arm in ('mix','evaluation') else 'updates')
            progress += ' ' + unit
        rows.append(f'<tr><th scope="row">{title}</th><td>{number}</td><td>{state}</td>'
                    f'<td>{progress}</td><td>{seconds/60:.0f} / {limit}</td><td>{remaining}</td></tr>')
    if not rows:
        return ''
    caption = ('Each job collects ten sets of training predictions, fits one reader for 9,600 updates, then generates '
               '189 batches of test attempts. Evaluation needs all three jobs. Times cover the current stage only. '
               'This is a saved snapshot.' if width else
               'Remaining time is an estimate at the last check. This saved notebook updates when rebuilt. Training progress alone tells us nothing about test accuracy.')
    if c8 or c9 or c10 or c11:
        caption = ('One GH200 per job. Training counts optimizer updates. Evaluation requires four successful exports. '
                   'Times refer to the current stage at the saved timestamp.')
    if archived:
        caption = ('Archived 23 December snapshot. The table shows progress at that time. '
                   'Completion and evaluation remain unverified. No current ETA is available.')
    return f"""<div class="status">
      <div class="byline"><h2>Isambard job snapshot</h2><span class="muted">{checked} UTC</span></div>
      <div class="scroll" tabindex="0" role="region" aria-label="Isambard job status">
      <table><thead><tr><th>Experiment</th><th>Job</th><th>State</th><th>Progress</th>
      <th>Minutes / limit</th><th>Remaining</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
      </div>
      <p class="caption">{caption}</p></div>"""


def render(root: Path, stamp: str) -> str:
    root = Path(root)
    timestamp = datetime.strptime(stamp, '%Y-%m-%d %H:%M')
    a2, a3, opp, selector, job = (load(root, 'normalized', name) for name in
                                  ('evaluate', 'score', 'opportunity', 'selector', 'score_job'))
    audit, c6 = (load(root, 'cooperative', name) for name in ('c6_coverage','c6_results'))
    require(opp['verified'] and not a3['passes'] and audit['exploratory'] and
            a3['primary'] == 'exact' and a3['tested'] == 'full' and a3['baseline'] == 'local'
            and a3['deployment']['job'] == job['id'] == opp['job'], 'summary needs review')
    d = opp['exploratory_local']['exact']['energy']
    p = a3['comparisons']['full-local']['metrics']['exact']
    counts = opp['opportunity']['exact']['by_time']
    score_date = datetime.fromisoformat(job['end']).strftime('%d %b %Y')
    html = (HERE / 'brief.html').read_text()
    fields = dict(CSS=(HERE / 'brief.css').read_text(), JS=(HERE / 'brief.js').read_text(),
                  WHEN=timestamp.strftime('%d %b %Y · %H:%M UTC'), DATE=score_date,
                  SCORES=scoreboard(a2,a3,selector), DELTA=f'{d["change_pp"]:+.2f}',
                  WON=str(d['gains']), LOST=str(d['losses']), DCI=interval(d['ci95']),
                  PGAP=f'{-p["change_pp"]:.2f}', PCI=interval(p['paired_ci95_pp'],3),
                  FIRST=f'{counts[0]:,}', LAST=f'{counts[-1]:,}', ADDED=str(counts[-1]-counts[0]),
                  MIXTURE=mixture(audit['public'],a3,opp), STATUS=fit_status(root), ROLES=roles(root),
                  **correction(c6,audit['development']), **matched(root,a3,require,interval,score_row))
    for k, label in [('log','Dated studies'), ('program/reader','Training curves'),
                     ('papers','Papers'), ('reference','Definitions'), ('cooperative/c6','Full C6 analysis')]:
        fields[k.upper().replace('/','_')] = archive(k, label)
    local = next(r['mean']['exact'] for r in a3['rows'] if r['id'] == 'local')
    reference = next(p['score'] for p in papers() if p['id'] == 'ebr-maze-exact-5x16')
    gap = local - float(reference.rstrip('%'))
    require(gap > 0, 'review published comparison')
    fields.update(LOCALRATE=f'{local:.2f}%', PAPERFIVE=reference, GAP=f'{gap:.2f}')
    fields['ARCHIVE'] = ARCHIVE
    fields['C9_RESULTS'] = c9_result(root)
    fields['C10_RESULTS'] = brief_c10.result(root)
    if fields['C10_RESULTS'] and fields['C9_RESULTS']:
        previous = fields['C9_RESULTS'].replace('<h1>', '<h2>').replace('</h1>', '</h2>')
        fields['C9_RESULTS'] = ('<details class="fold"><summary>C9 · Two roles within one solver</summary>'
                                + previous + '</details>')
    fields['C9_RESULTS'] = matched_retries(root) + fields['C9_RESULTS']
    fields['C8_RESULTS'] = c8_result(root, after_c9=bool(fields['C9_RESULTS']))
    fields['LATEST'] = latest_board(root, score_row, after_c8=bool(fields['C8_RESULTS']))
    fields['EARLIER'] = ('<h2 class="previous">Earlier benchmarks and published results</h2>'
                         if fields['LATEST'] or fields['C8_RESULTS'] else '<h1>What changes when we vary the EBR weights?</h1>')
    fields['NEXTTITLE'] = 'Scaling &amp; runs' if fields['STATUS'] else 'Next tests'
    if fields['MIXROWS']:
        fields['DATE'] = '21–22 Dec 2026'
    evidence = root/'experiments/normalized/evidence'
    c8 = (evidence/'c8.json').is_file()
    c9 = (evidence/'c9.json').is_file()
    c10 = (evidence/'c10.json').is_file()
    c11 = (evidence/'c11.json').is_file()
    if c8 or c9 or c10 or c11 or fields['LATEST']:
        start = html.index('    <h1>How many attempts should share 336 steps?')
        end = html.index('    {{ROLES}}',start)
        study = ((HERE / 'brief_c8.html').read_text() if c8 or c9 or c10 or c11
                 else '    {{STATUS}}\n    {{WIDTH}}\n')
        fields['RUN_TITLE'] = ('C9 · Do two roles help with independent training examples?' if c9
                               else 'Training and scaling studies')
        fields['RUN_INTRO'] = ('C9 keeps the two roles from C8 but restores the original EBR training schedule. '
                               'Each row follows its own maze and stopping decision. Both roles learn from the ordinary loss. '
                               'We repeat the test with three training seeds and include a shared-weight control.'
                               if c9 else
                               'C8 found more reference grids by mixing two roles within one model. '
                               'The improvement in exact returns remained uncertain. '
                               '<a href="#benchmark">See the matched comparison →</a>'
                               if fields['C8_RESULTS'] else
                               'C8 tests whether two roles in one EBR can find more reference grids. '
                               'The evaluation needs all four trained models.')
        fields['RUN_PLAN'] = ('''<details class="fold"><summary>What must C9 demonstrate on Maze-Hard?</summary>
      <p>Each model starts from scratch on the original 1,000 training mazes. We use 50,000 updates with 64 independent rows. The fourth run shares all weights between roles and uses the same two half-batches to check for implementation effects.</p>
      <p>Each of the 1,000 public test mazes gets eight attempts of 42 steps. We compare four of each role with eight A, eight B and the original EBR for that seed. We also evaluate a pair of separately trained EBRs. All methods use the frozen reader trained on the original solver for that seed.</p>
      <p>The main test asks whether the reference appears more often with mixed roles than with each of the three single-model alternatives. Each comparison must improve at all three seeds and have a positive lower 95% bound when resampling whole mazes. We apply the same test to exact answers returned by the reader. Each maze keeps all three draws and both role orders together. <a href="#benchmark">Review the matched results →</a></p>
    </details>''' if c9 else '')
        if c10:
            fields.update(
                RUN_TITLE='C10 · Can new attempts help without losing good ones?',
                RUN_INTRO=('On Maze-Hard we keep four original EBR attempts untouched. Four more start '
                           'with fresh noise and use a learned generator to change how the solver updates '
                           'its state. The baseline uses all eight original attempts with the same starts '
                           'and noise. Each attempt runs 42 steps, for 336 solver steps per maze.'),
                RUN_PLAN=C10_PLAN + brief_c10.reference(root))
        if c11:
            previous = ('<details class="fold" id="c10-study"><summary>C10 · Previous design and controls</summary>'
                        + fields['RUN_PLAN'] + '</details>' if c10 else '')
            fields.update(
                RUN_TITLE='C11 · Can four attempts guide the next four?',
                RUN_INTRO=('On Maze-Hard, four ordinary EBR attempts finish first and keep their answers. '
                           'A small generator then guides four fresh starts. We compare this with giving '
                           'the same solver eight ordinary starts using identical noise. '
                           'The key question is how often we find a valid solution and how often the reader returns it.'),
                RUN_PLAN=C11_PLAN + previous)
            if json.loads((evidence/'c11.json').read_text())['checked'] == LAST_PRE_BREAK_CHECK:
                fields['WHEN'] = 'Jobs as of ' + fields['WHEN']
                fields['RUN_INTRO'] = ('<strong>Awaiting verified results.</strong> ' + fields['RUN_INTRO'])
        completed = width_result(root)
        study = study.replace('{{WIDTH}}',completed or '<p>W1 · The matched depth comparison is awaiting a verified score.</p>')
        html = html[:start]+study+html[end:]
    for name, value in fields.items():
        html = html.replace('{{' + name + '}}', value)
    require('{{' not in html and '/Users/' not in html and '/lus/' not in html, 'unresolved template')
    return '\n'.join(line.rstrip() for line in html.splitlines()) + '\n'
