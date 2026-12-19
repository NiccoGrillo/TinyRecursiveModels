"""Reproduce the two Maze-Hard SVGs with the Python standard library.

python -m experiments.alternative_descent.plot_cost
Use --input REPORT.json --out DIRECTORY to plot a separate analysis.
"""
import argparse
from html import escape
import json
import math
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
INK, MUTED, GRID, TINT = '#14394e', '#506a7b', '#d7e2e7', '#edf4f6'
TEAL, RUST, PURPLE = '#007568', '#b04920', '#74519a'
MODELS = {
    'released': ('Released EBR', INK, 'circle', ''),
    'serial': ('Continued serial EBR', RUST, 'triangle', '9 5'),
    'width': ('Learned latent width', PURPLE, 'square', '3 4'),
    'opposed': ('Opposed proposals', TEAL, 'diamond', ''),
}
MODES = {
    'self': 'Neutral response only',
    'remove_a': 'Omit response A',
    'remove_b': 'Omit response B',
    'displace': 'Displace both responses',
}


class Figure:
    def __init__(self, height, report, title, description):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" '
            f'viewBox="0 0 1200 {height}" role="img" aria-labelledby="title description">',
            f'<title id="title">{escape(title)}</title><desc id="description">{escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Helvetica,Arial,sans-serif" style="font-variant-numeric:tabular-nums">',
        ]
        recipe = {'original': 'ORIGINAL TARGETS', 'd4': 'D4 TARGETS   /   RETROSPECTIVE'}[report['recipe']]
        n = report['primary']['puzzles']
        self.text(40, 35, f'MAZE-HARD     /     {recipe}     /     {n:,} PUZZLES', 14, TEAL, bold=True)
        self.text(40, 78, title, 31, bold=True)
        self.text(40, 108, description, 17, MUTED)

    def text(self, x, y, label, size=16, color=INK, anchor='start', bold=False):
        self.svg.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" fill="{color}" '
                        f'font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(label))}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1, dash=''):
        style = f' stroke-dasharray="{dash}"' if dash else ''
        self.svg.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" '
                        f'stroke="{color}" stroke-width="{width}"{style}/>')

    def band(self, y, height, color=TINT):
        self.svg.append(f'<rect x="34" y="{y}" width="1132" height="{height}" fill="{color}"/>')

    def marker(self, x, y, shape, color):
        if shape == 'circle':
            self.svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="white" '
                            f'stroke="{color}" stroke-width="2.5"/>')
        else:
            path = {'diamond': 'M0 -7L7 0 0 7 -7 0Z', 'triangle': 'M0 -8L8 6 -8 6Z',
                    'square': 'M-6 -6H6V6H-6Z'}[shape]
            self.svg.append(f'<path transform="translate({x:.2f},{y:.2f})" d="{path}" '
                            f'fill="{color}" stroke="white" stroke-width="1.3"/>')

    def render(self):
        return '\n'.join([*self.svg, '</g></svg>', ''])


def ticks(low, high):
    """Choose readable reference lines and keep coincident observations visible."""
    if low == high:
        pad = max(.01*abs(low), .05)
        low, high = low-pad, high+pad
    rough = max(high-low, 0.1) / 5
    power = 10 ** math.floor(math.log10(rough))
    step = next(v*power for v in (1, 2, 2.5, 5, 10) if v*power >= rough)
    a, b = math.floor(low/step), math.ceil(high/step)
    return [i*step for i in range(a, b+1)]


def scale(lo, hi, left, right):
    return lambda v: left + (v-lo)*(right-left)/(hi-lo)


def signed(v):
    return ('0.00' if abs(v) < .005 else f'{v:+.2f}').replace('-', '−')


def comparison(report):
    primary = report['primary']
    opposed = primary['arms']['opposed']['percent']
    rows = [(MODELS[key][0], primary['arms'][key]['percent'], effect)
            for key, effect in primary['opposed_minus'].items()]
    passes = sum(row[2]['ci95_pp'][0] > 0 for row in rows)
    test = 'Primary comparison' if report['decisive'] else 'Retrospective comparison'
    test += ' of opposed proposals against each rival'
    groups = [(test, f'Positive lower bounds in {passes} of {len(rows)} comparisons', rows)]
    for arm, source in [('opposed', report['interventions']), ('width', report['interventions'].get('width'))]:
        if not source or not source['full_minus_replay']:
            continue
        rows = []
        for mode, name in MODES.items():
            result = source['full_minus_replay'].get(mode)
            if result:
                effect = result['336']
                if len(effect['fits']) == 1:
                    name += f"  (seed {effect['fits'][0]['seed']})"
                rows.append((name, effect['replay_percent'], effect))
        groups.append((MODELS[arm][0] + ' with altered writes', 'Full model minus replay at the same work', rows))

    values = [v for _, _, rows in groups for _, _, effect in rows
              for v in (*effect['ci95_pp'], effect['delta_pp'])]
    grid = ticks(min(-.05, *values), max(.05, *values))
    x = scale(grid[0], grid[-1], 414, 738)
    footer = 178 + sum(48+44*len(rows) for _, _, rows in groups)
    f = Figure(footer+140, report, 'Paired changes in exact maze accuracy',
               f'Opposed proposals solved {opposed:.2f}% of mazes with five starts of 336 steps each. '
               'Positive values favor the full model.')
    f.text(44, 153, 'Comparison policy', bold=True)
    for center, title in [(323, 'Exact'), (576, 'Change in percentage points'),
                          (881, 'Change and 95% interval'), (1045, 'Gains'), (1130, 'Losses')]:
        f.text(center, 153, title, 16, INK, 'middle', True)
    y = 172
    for title, note, rows in groups:
        f.band(y, 36)
        f.text(44, y+24, title, bold=True)
        f.text(1155, y+24, note, 15, MUTED, 'end')
        y += 36
        for tick in grid:
            f.line(x(tick), y, x(tick), y+44*len(rows), MUTED if tick == 0 else GRID, 1.5 if tick == 0 else 1)
        for name, solved, effect in rows:
            low, high = effect['ci95_pp']
            delta = effect['delta_pp']
            color = TEAL if low > 0 else RUST if high < 0 else MUTED
            f.text(44, y+28, name)
            f.text(323, y+28, f'{solved:.2f}%', anchor='middle')
            f.line(x(low), y+22, x(high), y+22, color, 3)
            for value in (low, high):
                f.line(x(value), y+16, x(value), y+28, color, 2)
            f.marker(x(delta), y+22, 'diamond', color)
            f.text(881, y+28, f'{signed(delta)}   [{signed(low)}, {signed(high)}]', 16, color, 'middle', True)
            for center, key in [(1045, 'gains'), (1130, 'losses')]:
                f.text(center, y+28, f'{effect[key]:,}', anchor='middle')
            y += 44
        y += 12
    for tick in grid:
        f.text(x(tick), y+9, f'{tick:g}'.replace('-', '−'), 14, MUTED, 'middle')
    f.line(40, footer+28, 1160, footer+28)
    count = report['bootstrap']['resamples']
    f.text(40, footer+56, f'Intervals use {count:,} paired resamples of puzzles, conditional on the fitted models and draws.', 16, MUTED)
    f.text(40, footer+83, 'Gains and losses count matched maze, fit and draw combinations. One-fit controls repeat across both fits.', 16, MUTED)
    missing = len(report['interventions']['missing'])
    note = (f'This report covers {8-missing} of 8 intervention runs for opposed proposals. Only matched fits are shown.' if missing else
            'The altered writes affect every pass. These comparisons measure reliance on the responses across the full run.')
    f.text(40, footer+110, note, 16, MUTED)
    return f.render()


def measures(report):
    """Each point combines mean solve rate with pooled seconds per input."""
    series = {}
    for arm in MODELS:
        runs = [r for r in report['runs'] if r['arm'] == arm and r['mode'] == 'full']
        points = []
        for endpoint in (report['secondary']['half'], report['primary']):
            budget = endpoint['budget']
            group = [p for r in runs for p in r['five_start_points'] if p['budget'] == budget]
            solved = endpoint['arms'][arm]['percent']
            if (not runs or len(group) != len(runs) or
                    any(p['charged_steps'] != budget*endpoint['starts'] for p in group) or
                    not math.isclose(mean(p['exact_percent'] for p in group), solved, abs_tol=1e-8)):
                raise ValueError(f'Inconsistent cost or accuracy for {arm} at {budget} steps')
            ms = mean(p['ms_per_puzzle'] for p in group)
            if not (math.isfinite(ms) and ms > 0 and 0 <= solved <= 100):
                raise ValueError(f'Invalid measurement for {arm} at {budget} steps')
            points.append((budget*endpoint['starts'], ms, solved))
        series[arm] = points
    return series


def performance(report):
    series = measures(report)
    all_points = [point for pair in series.values() for point in pair]
    ys = [p[2] for p in all_points]
    times = [p[1] for p in all_points]
    pad = max(.25, .10*(max(ys)-min(ys)))
    ygrid = [v for v in ticks(max(0, min(ys)-pad), min(100, max(ys)+pad)) if 0 <= v <= 100]
    y = scale(ygrid[0], ygrid[-1], 446, 195)
    f = Figure(835, report, 'Exact accuracy at two inference budgets',
               'Each model takes five starts and returns the endpoint with the lowest energy. '
               'Lines connect the two measured budgets.')
    for axis, title in enumerate(('A  ·  Charged descent steps per maze', 'B  ·  GH200 milliseconds per maze')):
        left, right = 106+577*axis, 565+577*axis
        grid = sorted(set(p[0] for p in all_points)) if axis == 0 else ticks(min(times), max(times))
        x = scale(grid[0], grid[-1], left+18, right-18)
        f.text(left-63, 160, title, 20, bold=True)
        for v in ygrid:
            f.line(left, y(v), right, y(v))
            f.text(left-14, y(v)+5, f'{v:g}%', 15, MUTED, 'end')
        for v in grid:
            f.line(x(v), 195, x(v), 446)
            f.text(x(v), 475, f'{v:,}' if axis == 0 else f'{v:g}', 15, MUTED, 'middle')
        for arm, (a, b) in series.items():
            _, color, _, dash = MODELS[arm]
            f.line(x(a[axis]), y(a[2]), x(b[axis]), y(b[2]), color, 2.6, dash)
        for arm, pair in series.items():
            _, color, shape, _ = MODELS[arm]
            for point in pair:
                f.marker(x(point[axis]), y(point[2]), shape, color)

    f.band(508, 60)
    f.text(46, 547, 'Model', bold=True)
    for k, point in enumerate(series['released']):
        center = 548+400*k
        f.text(center, 531, f'{point[0]:,} charged steps', 16, INK, 'middle', True)
        for i, label in enumerate(('Exact', 'ms / maze', 'Mazes / s')):
            f.text(center+(i-1)*126, 555, label, 15, MUTED, 'middle')
    for i, (arm, pair) in enumerate(series.items()):
        label, color, shape, dash = MODELS[arm]
        row = 593+37*i
        f.line(44, row-5, 91, row-5, color, 2.6, dash)
        f.marker(68, row-5, shape, color)
        f.text(105, row, label, 17, color, bold=True)
        for k, (_, ms, solved) in enumerate(pair):
            for j, value in enumerate((f'{solved:.2f}%', f'{ms:.2f}', f'{1000/ms:,.1f}')):
                f.text(548+400*k+(j-1)*126, row, value, 17, INK, 'middle', j == 0)
    f.line(748, 517, 748, 716, '#c2d3da')
    f.line(40, 725, 1160, 725)
    f.text(40, 755, 'Charged work counts steps across all starts and branches. Measured time also includes the writer and final selection.', 16, MUTED)
    f.text(40, 782, f'Batch throughput uses all 1,000 mazes, two draws and batches of {report["batch"]}. '
           'Exact accuracy uses test rows 192 through 999.', 16, MUTED)
    f.text(40, 809, 'Opposed proposals and latent width each average two fits. Rates use total inputs divided by total measured seconds.', 16, MUTED)
    return f.render()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE/'evidence'/'original.json')
    parser.add_argument('--out', type=Path, default=HERE)
    args = parser.parse_args()
    report = json.loads(args.input.read_text())
    charts = {'comparison.svg': comparison(report), 'performance.svg': performance(report)}
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, svg in charts.items():
        (args.out/filename).write_text(svg, encoding='utf-8')


if __name__ == '__main__':
    main()
