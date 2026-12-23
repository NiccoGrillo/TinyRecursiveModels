"""W1 notebook disclosure, receipt failures and paired timing."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from .brief_width import SEEDS, _time, latest_board, width_result


ROOT = Path(__file__).resolve().parents[3]
FOLDER = Path('experiments/normalized/evidence')
RESULT = 'width_results.json'


class WidthDisclosure(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dir = self.root/FOLDER
        self.dir.mkdir(parents=True)
        for name in ('width.json', 'wfit1.sha256', 'wscore1.sha256', 'score.json', 'score_receipts.sha256'):
            shutil.copyfile(ROOT/FOLDER/name, self.dir/name)

    def test_no_result(self):
        self.assertEqual(width_result(self.root), '')

    def test_unverified_job(self):
        ledger = json.loads((self.dir/'width.json').read_text())
        score = next(j for j in ledger['jobs'] if j['arm'] == 'score')
        score['verified'] = False
        (self.dir/'width.json').write_text(json.dumps(ledger))
        (self.dir/RESULT).write_text(json.dumps({'deployment': {'job': score['id']}}))
        with self.assertRaisesRegex(ValueError, 'unverified job'):
            width_result(self.root)

    def test_inconsistent_audit(self):
        for name in (RESULT,'width_choices.json'):
            shutil.copyfile(ROOT/FOLDER/name, self.dir/name)
        path = self.dir/'width_choices.json'
        audit = json.loads(path.read_text())
        audit['reader_errors']['mix_w16d21']['other_strict_when_reference'] += 1
        path.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError, 'reader error breakdown'):
            latest_board(self.root, None)

    def test_step21_replay(self):
        for name in (RESULT, 'width_prefix.json'):
            shutil.copyfile(ROOT/FOLDER/name, self.dir/name)
        rendered = width_result(self.root)
        self.assertIn('id="w1-prefix"', rendered)
        self.assertIn('94.41%', rendered)
        path = self.dir/'width_prefix.json'
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'step 21 replay'):
            width_result(self.root)

    def test_pairing(self):
        # A timing unit test only. No scored predictions or deployment receipts.
        timing = {}
        for i, seed in enumerate(SEEDS):
            sample = dict(layouts=136, width=8, logical_depth=42, steps=336, executed_depth=84,
                          native_packed=False, paired_with_scored_policy=True,
                          timing_matches_scored_choices=True, grids_changed=0, energies_changed=0,
                          choices_changed=0, answers_changed=0, ms_per_layout={'total': i+1})
            timing[str(seed)] = dict(batch=16, batches=[*range(8),62], sampled_rows=136,
                                     padded_rows=8, canonical={'w8d42':sample})
        self.assertEqual(_time(timing, 8, 42), '2.00')
        for field in ('grids_changed','energies_changed','choices_changed','answers_changed'):
            sample[field] = 1
            self.assertEqual(_time(timing, 8, 42), '—')
            sample[field] = 0
        sample['paired_with_scored_policy'] = False
        self.assertEqual(_time(timing, 8, 42), '—')

    @unittest.skipUnless((ROOT/FOLDER/RESULT).is_file(), 'awaiting verified W1 aggregate')
    def test_real_aggregate_and_tampering(self):
        path = self.dir/RESULT
        shutil.copyfile(ROOT/FOLDER/RESULT, path)
        document = width_result(self.root)
        self.assertEqual(document.count('<details'), 1)
        self.assertEqual(document.count('<th scope="row">'), 9+4+8)
        d = json.loads(path.read_text())
        self.assertIn(f'{d["rates"]["w8d42"]["percent"]["local"][0]:.3f}%', document)
        self.assertIn(f'{d["rates"]["w16d21"]["percent"]["available"][0]:.3f}%', document)
        self.assertIn(f'{d["mechanism"]["exact"]["lost_by_continuing"]:,}', document)
        path.write_bytes(path.read_bytes()+b'\n')
        with self.assertRaisesRegex(ValueError, 'digest'):
            width_result(self.root)
        shutil.copyfile(ROOT/FOLDER/RESULT, path)
        snapshot = self.dir/'width.json'
        ledger = json.loads(snapshot.read_text())
        parent = d['deployment']['fits'][0]['job']
        next(j for j in ledger['jobs'] if j['id'] == parent)['weights'] = ''
        snapshot.write_text(json.dumps(ledger))
        with self.assertRaisesRegex(ValueError, 'reader or backbone'):
            width_result(self.root)
