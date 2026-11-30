"""Measure how many puzzles the fixed pivot/propagation policy can solve on its first true path."""
import argparse
import json
from pathlib import Path
import numpy as np
from .search import CAPS, solve


def run(records):
    rows = []
    for row in records:
        target = row['solution']
        perfect = np.zeros((81,9))
        perfect[np.arange(81),np.array(target)-1] = 1
        answer, used = solve(row['board'], perfect, max(CAPS))
        assert answer is None or answer == target
        rows.append(dict(id=row['id'], true_path_sweeps=used if answer is not None else None))
    return dict(rows=rows, correct={cap: sum(r['true_path_sweeps'] is not None and r['true_path_sweeps']<=cap for r in rows)
                                    for cap in CAPS})


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    records=json.loads(args.data.read_text())
    assert [r['id'] for r in records]==json.loads(Path(__file__).with_name('manifest.json').read_text())['ids']
    args.out.write_text(json.dumps(run(records),separators=(',',':'))+'\n')
