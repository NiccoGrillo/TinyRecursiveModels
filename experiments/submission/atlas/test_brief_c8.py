"""Only matched, fully scored C8 decisions belong on the scoreboard."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from . import brief_c8 as view


ROOT = Path(__file__).resolve().parents[3]
FOLDER = Path('experiments/normalized/evidence')


class C8Disclosure(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/FOLDER
        self.folder.mkdir(parents=True)
        for name in ('c8.json','c8fit1.sha256','c8score1.sha256','score.json','score_receipts.sha256'):
            shutil.copyfile(ROOT/FOLDER/name, self.folder/name)
        self.path = self.folder/'c8_results.json'
        self.raw = (ROOT/FOLDER/self.path.name).read_bytes()

    def test_completed_jobs_alone_are_not_a_score(self):
        self.assertEqual(view.result(self.root), '')

    def test_verified_results(self):
        html = view.result(ROOT)
        self.assertEqual(html.count('id="row-c8-'), 9)
        for text in ('C8 missed the full success criterion.', '1.77 to 2.30 million',
                     '88.10%', '95.12%', '86.88%', '97.92%', '95.03%', '46.43',
                     '5,707', '5,213', '173 opportunities', '8 from B',
                     '+2.65 (+1.70 to +3.67)', '+0.28 (−0.38 to +0.97)',
                     '72.53%', '48.70%', '94.70%', '86.95%', '9,600 updates', 'three draws'):
            self.assertIn(text, html)

    def test_fresh_groups(self):
        self.path.write_bytes(self.raw)
        src = ROOT/FOLDER/'c8_repeat.json'
        data = json.loads(src.read_text())
        path = self.folder/src.name
        path.write_bytes(src.read_bytes())
        html = view.result(self.root)
        for text in ('87.2%', '30.3%', '25.6%', '88.7%', '494 times', 'In 337'):
            self.assertIn(text, html)
        data['split_pair']['exact']['A_only']['fresh_comparisons'] += 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'fresh comparisons'):
            view.result(self.root)

    def test_exploratory_reader_audit(self):
        self.path.write_bytes(self.raw)
        src = ROOT/FOLDER/'c8_audit.json'
        audit = json.loads(src.read_text())
        path = self.folder/src.name
        path.write_bytes(src.read_bytes())
        html = view.result(self.root)
        for text in ('540 of 3,000','1,291 of 3,000','250 of 297','76 of 345'):
            self.assertIn(text, html)
        audit['damage']['tied_mean']['picked_damaged'] += 1
        path.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError, 'endpoint errors'):
            view.result(self.root)
        audit['aggregate'] = '0'*64
        path.write_text(json.dumps(audit))
        with self.assertRaisesRegex(ValueError, 'audit provenance'):
            view.result(self.root)

    def test_altered_aggregate(self):
        self.path.write_bytes(self.raw+b' ')
        with self.assertRaisesRegex(ValueError, 'aggregate'):
            view.result(self.root)

    def test_parent_mismatch(self):
        self.path.write_bytes(self.raw)
        path = self.folder/'c8.json'
        snapshot = json.loads(path.read_text())
        snapshot['jobs'][0]['weights'] = '0'*64
        path.write_text(json.dumps(snapshot))
        with self.assertRaisesRegex(ValueError, 'solver or role'):
            view.result(self.root)

    def test_wrong_transfer_reader(self):
        d = json.loads(self.raw)
        d['deployment']['reader'] = '0'*64
        sealed = (json.dumps(d['deployment'], indent=2)+'\n').encode()
        d['sealed'] = hashlib.sha256(sealed).hexdigest()
        changed = json.dumps(d).encode()
        self.path.write_bytes(changed)
        path = self.folder/'c8.json'
        snapshot = json.loads(path.read_text())
        ev = next(j for j in snapshot['jobs'] if j['arm'] == 'score')
        ev.update(aggregate=hashlib.sha256(changed).hexdigest(), sealed=d['sealed'])
        path.write_text(json.dumps(snapshot))
        with self.assertRaisesRegex(ValueError, 'reader'):
            view.result(self.root)

    def test_bad_timing(self):
        run = json.loads(self.raw)['deployment']
        run['records'][0]['timing']['live']['aa']['ms_per_layout']['total'] += 2
        with self.assertRaisesRegex(ValueError, 'elapsed time'):
            view._times(run)
        run = json.loads(self.raw)['deployment']
        run['records'].pop()
        with self.assertRaisesRegex(ValueError, 'timing repeats'):
            view._times(run)

    def test_mixed_counts_and_gate(self):
        d = json.loads(self.raw)
        d['rates']['split_pair']['mix']['correct']['local'][0] += 1
        with self.assertRaisesRegex(ValueError, 'rate or count'):
            view._rates(d)
        d = json.loads(self.raw)
        d['gate']['local_exact'] = True
        with self.assertRaisesRegex(ValueError, 'primary comparison'):
            view._rates(d)
