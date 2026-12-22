"""Read-only real evidence plus corrupted copies in temporary directories."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from .brief_roles import roles


ROOT = Path(__file__).resolve().parents[3]
FOLDER = Path('experiments/normalized/evidence')


class RolesDisclosure(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dir = self.root/FOLDER
        self.dir.mkdir(parents=True)
        for name in ('roles.json','c7.json','roleeval1.sha256','roles1.sha256','fold1.sha256',
                     'score.json','score_receipts.sha256','roles_overlap.json','mix.json'):
            shutil.copyfile(ROOT/FOLDER/name,self.dir/name)

    def test_receipts_and_numbers(self):
        html = roles(ROOT)
        self.assertEqual(html,roles(self.root))
        self.assertTrue(html.startswith('<details class="fold" id="c7-results">'))
        self.assertNotIn('<script',html)
        for text in ('88.93%', '88.90%', '95.00%', '95.03%', '92.60%', '96.03%',
                     '46.53', '46.45', '10 exact matches', 'lost <b>9</b>', '-0.27 to +0.33',
                     '+0.1 / -0.1 / +0.1','50,000 resamples', '3,000 decisions', '0.81%', '442 comparisons', '185 and the reader returned it in 94'):
            self.assertIn(text,html)

    def test_absence_is_not_a_score(self):
        (self.dir/'roles.json').unlink()
        self.assertEqual(roles(self.root),'')

    def test_source_and_aggregate_digests(self):
        for name in ('roleeval1.sha256','roles1.sha256','fold1.sha256','score.json','roles.json','roles_overlap.json','mix.json'):
            with self.subTest(name=name):
                f = self.dir/name
                old = f.read_bytes()
                f.write_bytes(old+b'\n')
                with self.assertRaises(ValueError):
                    roles(self.root)
                f.write_bytes(old)

    def test_parent_and_teacher_chain(self):
        path = self.dir/'c7.json'
        old = json.loads(path.read_text())
        for arm,key,value in [('evaluation','parents','123'),('roles','step',2200),
                              ('fold0','parents','709'),('fold1','verified',False)]:
            with self.subTest(arm=arm):
                data = json.loads(json.dumps(old))
                next(j for j in data['jobs'] if j['arm']==arm)[key] = value
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    roles(self.root)

    def test_evaluation_fields_after_receipt(self):
        path = self.dir/'roles.json'
        old = path.read_text()
        job_path = self.dir/'c7.json'
        for change in (
                lambda d:d.update(seeds=[53,17,107]),
                lambda d:d['deployment']['fits'][0].update(local='wrong'),
                lambda d:d['deployment']['parent'].update(step=1200),
                lambda d:d['policies']['targeted']['exact'].update(reader_misses=109),
                lambda d:d['comparisons']['base']['metrics']['exact']['returned'].update(gains=11),
                lambda d:d['timing']['ordinary'].update(ms_per_maze=5)):
            data = json.loads(old)
            change(data)
            path.write_text(json.dumps(data))
            jobs = json.loads(job_path.read_text())
            receipt = next(j for j in jobs['jobs'] if j['arm']=='evaluation')
            receipt['aggregate'] = hashlib.sha256(path.read_bytes()).hexdigest()
            job_path.write_text(json.dumps(jobs))
            with self.assertRaises(ValueError):
                roles(self.root)
