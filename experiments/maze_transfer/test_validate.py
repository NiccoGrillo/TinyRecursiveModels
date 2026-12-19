"""Synthetic, independent integrity fixtures. No benchmark inputs required."""
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.maze_transfer import validate as audit


def snake(length=110, fork=False):
    """Single corridor, optionally with two ways around the first corner."""
    route = [0]
    for r in range(1, 11, 2):
        cols = range(30) if r % 4 == 1 else reversed(range(30))
        route.extend(r*30+c for c in cols)
        route.append(route[-1]+30)
    route = route[:length]
    q = ['#']*900
    for i in route:
        q[i] = ' '
    if fork:
        q[1] = ' '  # right, down ties down, right
    q[0], q[route[-1]] = 'S', 'G'
    a = q.copy()
    for i in route[1:-1]:
        a[i] = 'o'
    return ''.join(q), ''.join(a), str(length)


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        f.write(audit.HEADER.decode())
        writer = csv.writer(f)
        for r in rows:
            writer.writerow(('optional, source', *r))


def rotate(s):
    return ''.join(s[(29-c)*30+r] for r in range(30) for c in range(30))


class ValidatorTest(unittest.TestCase):
    def test_shortest_length_and_unique_path(self):
        stats, count = audit.check_route(*snake())
        self.assertEqual((stats['vertices'], stats['log2_shortest_paths'], count), (110, 0, 1))
        with self.assertRaisesRegex(ValueError, 'fewer than 110'):
            audit.check_route(*snake(109))

    def test_tied_alternative_fails_reference(self):
        q, a, r = snake(fork=True)
        stats, count = audit.check_route(q, a, r)
        self.assertEqual((count, stats['log2_shortest_paths']), (2, 1))
        other = list(a)
        other[1], other[30] = 'o', ' '
        with self.assertRaisesRegex(ValueError, 'canonical'):
            audit.check_route(q, ''.join(other), r)

    def test_reject_invalid_layout_answer_rating_and_wraparound(self):
        q, a, r = snake()
        for candidate in ((q[:-1], a, r), (q.replace('S', 'G'), a, r),
                          (q.replace('#', '.'), a, r), (q, a.replace('#', ' ', 1), r),
                          (q, a.replace('o', ' ', 1), r), (q, a, '109'), (q, a, '110.0')):
            with self.assertRaises(ValueError):
                audit.check_route(*candidate)
        isolated = '#'*29 + 'SG' + '#'*869
        with self.assertRaisesRegex(ValueError, 'unreachable'):
            audit.check_route(isolated, isolated, '110')

    def test_d4_wall_key_ignores_endpoints(self):
        q, _, _ = snake()
        key = audit.wall_key(q.encode().translate(audit.WALLS))
        seen = set()
        q = q.replace('S', ' ').replace('G', ' ')
        for _ in range(4):
            mirrored = ''.join(q[i:i+30][::-1] for i in range(0, 900, 30))
            for grid in (q, mirrored):
                seen.add(grid)
                self.assertEqual(key, audit.wall_key(grid.encode().translate(audit.WALLS)))
            q = rotate(q)
        self.assertEqual(len(seen), 8)

    def test_csv_counts_duplicate_and_excluded_geometry(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'candidate.csv'
            q, a, r = snake()
            write_rows(p, [(q, a, r), snake(fork=True)])
            result, keys, counts = audit.audit_file(p, set(), 2)
            self.assertEqual(counts, [1, 2])
            self.assertFalse(result['all_tied'])
            self.assertEqual(result['unique_shortest'], 1)
            self.assertEqual(result['sha256'], hashlib.sha256(p.read_bytes()).hexdigest())
            with self.assertRaisesRegex(ValueError, 'row count'):
                audit.audit_file(p, set(), 3)
            with self.assertRaisesRegex(ValueError, 'digest'):
                audit.audit_file(p, set(), expected_sha='a'*64)
            rotated = (rotate(q), rotate(a), r)
            write_rows(p, [rotated])
            with self.assertRaisesRegex(ValueError, 'overlaps'):
                audit.audit_file(p, keys)
            write_rows(p, [(q, a, r), rotated])
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                audit.audit_file(p, set())
            write_rows(p, [snake(fork=True)])
            self.assertTrue(audit.audit_file(p, set())[0]['all_tied'])

    def test_skip_answer_and_rating_bytes(self):
        class Guard(io.BytesIO):
            def read(self, n=-1):
                start = self.tell() - len(audit.HEADER)
                if n < 0 or start >= 0 and start % 1807 + n > 902:
                    raise AssertionError('attempted to read a label or rating')
                return super().read(n)

        q = snake()[0].encode()
        record = b','+q+b','+b'\xff'*905
        mask = bytes(int(x == ord('#')) for x in q)
        stream = Guard(audit.HEADER+record*2)
        keys = audit.exclusion_masks(stream, 2, hashlib.sha256(mask*2).hexdigest())
        self.assertEqual(keys, {audit.wall_key(mask)})
        stream.seek(0)
        with self.assertRaisesRegex(ValueError, 'digest'):
            audit.exclusion_masks(stream, 2, '0'*64)

    def test_ordered_ascii_sidecars(self):
        with tempfile.TemporaryDirectory() as d:
            unique, paths, report = (Path(d)/name for name in ('unique', 'counts', 'report'))
            args = ['validate', 'candidate.csv', '--unique', str(unique),
                    '--paths', str(paths), '--out', str(report)]
            result = {'candidate': {'rows': 3}}
            with patch('sys.argv', args), patch('sys.stdout', io.StringIO()), patch.object(
                    audit, 'validate', return_value=(result, [2**80, 1, 2])):
                audit.main()
            self.assertEqual(unique.read_bytes(), b'0\n1\n0\n')
            self.assertEqual(paths.read_bytes(), f'{2**80}\n1\n2\n'.encode('ascii'))
            self.assertEqual(json.loads(report.read_bytes()), result)


if __name__ == '__main__':
    unittest.main()
