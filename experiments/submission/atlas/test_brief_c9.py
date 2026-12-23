"""The notebook must preserve the failed C9 criterion and the original reader."""
import json
from pathlib import Path
import tempfile
import unittest

from . import brief, brief_c9


ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT/'experiments/normalized/evidence'
RAW = (FOLDER/'c9_results.json').read_bytes()


class C9Board(unittest.TestCase):
    def test_absence_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(brief_c9.result(Path(tmp)), '')
        doc = brief.render(ROOT, '2026-12-23 08:31')
        page = doc.split('id="benchmark" data-page>',1)[1].split('</section>',1)[0]
        self.assertEqual(page.count('<h1>'),1)
        self.assertLess(page.index('id="c9-results"'),page.index('id="c8-results"'))
        c9 = page.split('id="c8-results"',1)[0]
        self.assertEqual(c9.count('id="row-c9-'),5)
        for text in ('C9 missed both targets.', '93.81%', '84.86%', '88.59%', '89.85%',
                     '88.4%', '88.10%', '79.97%', '94.06%', '86.58%', '45.62', 'seed 107', '86.2%', '84.2%', '355 returned', '353 of them'):
            self.assertIn(text,c9)

    def test_damaged_receipts_and_counts(self):
        with self.assertRaisesRegex(ValueError, 'receipts'):
            brief_c9.verify(FOLDER, RAW+b' ')
        d = json.loads(RAW)
        d['by_seed']['107']['mix']['correct']['available'][0]+=1
        with self.assertRaisesRegex(ValueError, 'rate or count'):
            brief_c9.verify_rates(d)
        d = json.loads(RAW)
        d['gate']['available_exact']=True
        with self.assertRaisesRegex(ValueError, 'decision'):
            brief_c9.verify_rates(d)

    def test_replay_guard(self):
        d = json.loads(RAW)
        d['diagnostic_raw_reproduced'] = False
        self.assertIn('withheld',brief_c9.energy(d))
        d['diagnostic_raw_reproduced'] = True
        d['deployment']['records'][0]['replay_mismatches'] = 1
        self.assertNotIn('86.58%',brief_c9.energy(d))
        d['deployment']['records'][0]['replay_mismatches'] = 0
        d['diagnostic']['mix']['rates']['aligned']['percent']['strict'] = 100
        with self.assertRaisesRegex(ValueError, 'replay rate'):
            brief_c9.energy(d)

    def test_timing_and_draw_integrity(self):
        run = json.loads(RAW)['deployment']
        run['records'].pop()
        with self.assertRaisesRegex(ValueError, 'repeats'):
            brief_c9.times(run)
        run['records'][0]['timing']['live']['aa']['ms_per_layout']['total'] += 1
        with self.assertRaisesRegex(ValueError, 'elapsed time'):
            brief_c9.times(run)
