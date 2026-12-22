"""Audit the post-hoc W1 decision counts, keeping repeats clustered."""
import json
from pathlib import Path
import unittest

import numpy as np

from . import width_choices as audit


class WidthChoicesTest(unittest.TestCase):
    def test_return_is_split_by_joint_availability(self):
        f = np.zeros((2, 6, 4, 3), bool)
        f[0, [1, 2, 3, 4, 5], -1, :] = True
        f[1, [0, 2, 3, 4, 5], -1, :] = True
        f[0, [1, 2, 4], 0, :] = True
        f[1, [0, 3, 4], 0, :] = True
        f[1, 2, 0, 1:] = True
        self.assertEqual(audit.decompose(*f), dict(
            n=6, new=1, new_return=1, lost=1, lost_return=1, both=4, gained=1,
            displaced=1, displaced_to_valid=1, gained_from_valid=0, net=0))
        f[1, 1, 0, :] = True
        with self.assertRaises(ValueError):
            audit.decompose(*f)

    def test_other_valid_routes_are_distinct_from_failed_selection(self):
        f = np.zeros((5, 4, 3), bool)
        f[:3, -1, :] = True
        f[3, -1, 1:] = True
        f[0, 0, :] = True
        f[1, 0, 1:] = True
        self.assertEqual(audit.reader_errors(f), dict(other_strict_when_reference=1,
                         failed_strict_when_reference=1, failed_strict_when_only_alternative=1))
        f[4, 0, 1:] = True
        with self.assertRaises(ValueError):
            audit.reader_errors(f)

    def test_layout_is_the_unit(self):
        d = np.zeros((6, 3, audit.N), np.int8)
        d[0] = 1
        d[1] = -1
        self.assertIsNone(audit.interaction(d)['ci95'])
        d[:, :, :audit.N//2] = 1
        result = audit.interaction(d)
        self.assertEqual(result['by_anchor'], [50.0]*3)
        self.assertTrue(result['ci95'][0] < 48 < 52 < result['ci95'][1])

    def test_actual_decomposition(self):
        folder = Path(__file__).with_name('evidence')
        d = json.loads((folder/'width_choices.json').read_text())
        ref = json.loads((folder/'width_results.json').read_text())
        self.assertEqual((d['outcomes'], d['aggregate']), (ref['outcomes'], audit.DIGEST))
        for name, row in d['reader_errors'].items():
            exact, strict, _ = ref['rates'][name]['reader_misses']
            failed = row['failed_strict_when_reference']
            self.assertEqual(exact, failed + row['other_strict_when_reference'])
            self.assertEqual(strict, failed + row['failed_strict_when_only_alternative'])
        for key in audit.SCHEDULES:
            v = d['donors'][key]
            c = ref['contrasts']['mix_'+key+'_vs_'+key]
            self.assertEqual(v['new_return'] + v['gained'], c['local_exact']['gains'])
            self.assertEqual(v['lost_return'] + v['displaced'], c['local_exact']['losses'])
            self.assertEqual(v['new']-v['lost'], c['available_exact']['gains']-c['available_exact']['losses'])
            self.assertAlmostEqual(100*v['net']/v['n'], c['local_exact']['change_pp'], places=6)
        for key, v in d['contrasts'].items():
            a,b = (d['donors'][x] for x in key.split('_minus_'))
            self.assertAlmostEqual(100*(a['net']-b['net'])/18000, v['returned']['pp'], places=6)
