"""Plot the complete ten-fit training audit with no model or graphics imports.

From the repository root, run
    python3 -m experiments.alternative_descent.plot_training
after generating evidence/history.json with training_history.py.
"""
import argparse
from html import escape
import json
import math
from pathlib import Path

from experiments.consequence_reader.plot import Figure, GREEN, INK, ORANGE, SOFT


HERE = Path(__file__).resolve().parent
BLUE = '#236da0'
PURPLE = '#7653a1'
ARMS = {'serial': 'Serial', 'width': 'Free direction', 'opposed': 'Opposing answers'}
FITS = [('serial', 17), ('width', 17), ('width', 53), ('opposed', 17), ('opposed', 53)]
STATES = ('native', 'transformed', 'carry')
UPDATES = range(100, 8001, 100)


def curves(history, name):
    """Keep distinct fit identities and verify the 100-update denominators."""
    if name not in history['protocols']:
        raise ValueError(f'Provide a completed history including the {name} protocol')
    jobs = history['protocols'][name]['jobs']
    data = {(j['arm'], j['seed']): j['curve'] for j in jobs.values()}
    if len(jobs) != len(FITS) or set(data) != set(FITS):
        raise ValueError(f'{name} must include all five fits')
    for key, series in data.items():
        if len(series) != len(UPDATES):
            raise ValueError(f'incomplete curve for {key}')
        for end, row in zip(UPDATES, series):
            if (row['start'], row['end'], row['segments']) != (end-99, end, 2400):
                raise ValueError(f'unexpected window for {key} at {end}')
            totals = [row['solves'], row['segments']]
            if not 0 <= totals[0] <= totals[1]:
                raise ValueError(f'invalid solves for {key} at {end}')
            if name == 'recovery':
                pairs = [row['strata'][k] for k in STATES]
                if (any(not 0 <= a <= b for a, b in pairs)
                        or [sum(x) for x in zip(*pairs)] != totals):
                    raise ValueError(f'inconsistent recovery strata for {key} at {end}')
    return data


def rate(rows, state=None):
    """Pool counts, since fresh and carried segment counts vary across seeds."""
    solves = segments = 0
    for row in rows:
        a, b = row['strata'][state] if state else (row['solves'], row['segments'])
        solves += a
        segments += b
    if not segments:
        raise ValueError(f'empty {state} stratum')
    return 100 * solves / segments


def series(data, state=None, arm=None):
    selected = [data[k] for k in FITS if arm is None or k[0] == arm]
    return [rate(rows, state) for rows in zip(*selected)]


def path(fig, points, color, dash, width=2.7):
    d = ' L'.join(f'{x:.2f} {y:.2f}' for x, y in points)
    style = f' stroke-dasharray="{dash}"' if dash else ''
    fig.items.append(f'<path d="M{d}" fill="none" stroke="{color}" stroke-width="{width}"'
                     f' stroke-linejoin="round" stroke-linecap="round"{style}/>')


def panel(fig, left, top, title, lines):
    """Consistent 0–100% axes. A log update axis expands the first 300 updates."""
    fig.text(left, top, title, 18, bold=True)
    for offset, label, color, dash, _ in lines:
        x = left + offset
        path(fig, [(x, top+24), (x+28, top+24)], color, dash, 3.2)
        fig.text(x+36, top+29, label, 15, bold=True, color=color)
    x0, x1, bottom = left+51, left+467, top+253

    def xat(t):
        return x0 + (x1-x0)*math.log(t/100)/math.log(80)

    def yat(pct):
        return bottom - 1.94*pct

    for pct in (0, 25, 50, 75, 100):
        y = yat(pct)
        fig.line(x0, y, x1, y, '#aabad0' if pct == 0 else '#d8e2e7')
        fig.text(x0-10, y+5, f'{pct}%', 14, 'end', color=SOFT)
    for t in (100, 200, 500, 1000, 2000, 4000, 8000):
        x = xat(t)
        fig.line(x, yat(100), x, bottom+5, '#e6ecef')
        fig.text(x, bottom+23, f'{t:,}', 14, 'middle', color=SOFT)
    # Solid paths first. The breaks in the other strokes leave overlaps visible.
    for _, _, color, dash, values in sorted(lines, key=lambda row: bool(row[3])):
        points = [(xat(t), yat(p)) for t, p in zip(UPDATES, values)]
        path(fig, points, color, dash)
        for x, y in (points[0], points[-1]):
            fig.point(x, y, 3.1, color, 'white')


def endpoint_table(fig, data, top):
    fig.text(551, top, 'D · Final training window', 18, bold=True)
    fig.text(551, top+29, 'Original targets, updates 7,901–8,000', 15, color=SOFT)
    xs = (758, 872, 988)
    fig.text(551, top+64, 'Model and seed', bold=True)
    for x, label in zip(xs, ('Native', 'Transformed', 'Carried')):
        fig.text(x, top+64, label, anchor='middle', bold=True)
    fig.line(551, top+74, 1034, top+74)
    for i, key in enumerate(FITS + [None]):
        y = top + 96 + 32*i
        if key is not None:
            label = f'{ARMS[key[0]]} · {key[1]}'
            rows = [data[key][-1]]
        else:
            fig.items.append(f'<rect x="543" y="{y-21}" width="497" height="32" fill="#e8f4f0"/>')
            label, rows = 'All five fits', [v[-1] for v in data.values()]
        if i in (1, 3):
            fig.line(551, y-21, 1034, y-21, '#e6ecef')
        fig.text(551, y, label, 15, bold=key is None)
        for x, state in zip(xs, STATES):
            value = rate(rows, state)
            fig.text(x, y, f'{value:.2f}%', 15, 'middle', key is None, GREEN if key is None else INK)


def training(history):
    initial = curves(history, 'initial')
    corrected = curves(history, 'recovery')
    old, new = series(initial), series(corrected)
    fig = Figure('Maze-Hard training   /   How often did the full answer match?', 862)
    description = (f'Live training accuracy. The initial runs went from {old[0]:.2f}% to {old[-1]:.2f}%. '
                   f'The corrected runs went from {new[0]:.2f}% to {new[-1]:.2f}%. '
                   'Panels compare training targets, starting states and architectures. '
                   'The table lists final rates by fit and starting state.')
    fig.items.insert(2, f'<desc>{escape(description)}</desc>')
    fig.text(26, 63, 'A solve matches all 900 target symbols during training. Performance on unseen mazes is measured separately.',
             16, color=SOFT)
    fig.line(26, 82, 1034, 82)
    panel(fig, 26, 112, 'A · All training segments', [
        (0, 'Transformed targets', ORANGE, '8 5', old),
        (218, 'Original targets', GREEN, '', new),
    ])
    panel(fig, 551, 112, 'B · Original targets, by starting state', [
        (0, 'Native reset', BLUE, '7 5', series(corrected, 'native')),
        (148, 'Transformed reset', GREEN, '', series(corrected, 'transformed')),
        (345, 'Carried', PURPLE, '1 5', series(corrected, 'carry')),
    ])
    fig.line(26, 411, 1034, 411)
    panel(fig, 26, 447, 'C · Transformed resets with original targets', [
        (0, 'Serial', INK, '8 5', series(corrected, 'transformed', 'serial')),
        (107, 'Free direction', BLUE, '2 5', series(corrected, 'transformed', 'width')),
        (278, 'Opposing answers', GREEN, '', series(corrected, 'transformed', 'opposed')),
    ])
    endpoint_table(fig, corrected, 447)
    fig.line(26, 748, 1034, 748)
    fig.text(26, 772, 'Horizontal axes show the last update of each 100-update window on a log scale. Rates pool segment counts across fits.',
             15, color=SOFT)
    fig.text(26, 795, 'A native reset starts on the original maze. A transformed reset starts on a rotated or reflected maze and maps the memory',
             15, color=SOFT)
    fig.text(26, 817, 'back before supervision. Carried segments continue from the preceding segment on the same maze.', 15, color=SOFT)
    fig.text(26, 842, 'After the initial steps, all models spend 15 more updates. The serial model has depth 15 and the branching models have depth 7.',
             15, color=SOFT)
    return fig.render()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, default=HERE/'evidence/history.json')
    parser.add_argument('--out', type=Path, default=HERE/'training.svg')
    args = parser.parse_args()
    args.out.write_text(training(json.loads(args.history.read_text())), encoding='utf-8')
