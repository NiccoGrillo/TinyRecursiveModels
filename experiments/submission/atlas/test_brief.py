"""Portable notebook checks. Fixtures are synthetic and never published."""
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from . import brief


ROOT = Path(__file__).resolve().parents[3]
STAMP = '2026-12-22 11:45'


class Contents(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links, self.remote, self.visible = [], [], [], []

    def handle_starttag(self, name, attrs):
        d = dict(attrs)
        if 'id' in d:
            self.ids.append(d['id'])
        if name == 'a':
            self.links.append(d['href'])
        if name in ('link','iframe','script','img') and ('href' in d or 'src' in d):
            self.remote.append(d)
        if 'data-page' in d and 'hidden' not in d:
            self.visible.append(d['id'])


def simulated_mix(folder):
    a3 = json.loads((folder/'score.json').read_text())
    src = a3['deployment']
    seeds = a3['seeds']
    timing = dict(batch=16, per_policy_steps=336, probes=dict(canonical_noise=True,matched_initial=True,
                  live_replay=True,first_four=True), live={
                      k:dict(ms_per_layout=dict(total=44.5)) for k in ('split','plain','deep','mix_fwd','mix_rev')})
    deploy = dict(test=src['test'], train=src['train'], training_sha=src['training_sha'], job='123',
                  code=hashlib.sha256((folder/'mix1.sha256').read_bytes()).hexdigest(),
                  fits=[dict(seed=d['seed'], solver=d['solver'], local=d['readers']['local'], timing=timing)
                        for d in src['fits']])
    rates = {}
    for arm in ('mix','split','deep','plain','one'):
        times = 6 if arm in ('mix','one') else 3
        rates[arm] = {}
        for rule in ('local','vote','energy','available'):
            a = 765 if rule == 'available' else 750 + 10*(arm=='mix')
            rates[arm][rule] = {m:dict(n=1000*times, percent=a/10, correct=a*times,
                                      per_fit_or_pair=[a]*times, overlooked=(765-a)*times)
                                for m in ('exact','shortest','strict')}
    primary = dict(n=6000, gains=70, losses=10, net=60, change_pp=1, by_anchor_pp=[1,1,1],
                   paired_ci95_pp=[0.1,1.9])
    return dict(layouts=1000, draws=50000, anchors=seeds, deployment=deploy, sealed='a'*64, passes=True,
                ordered_pairs=[[17,53],[17,107],[53,107],[53,17],[107,17],[107,53]],
                primary='mix_vs_split.local.exact', rates=rates,
                contrasts=dict(mix_vs_split=dict(local=dict(exact=primary))))


class BriefTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for group, files in [('normalized', ['evaluate.json','score.json','selector.json','opportunity.json',
                                             'score_job.json','mix1.sha256']),
                             ('cooperative',['c6_coverage.json','c6_results.json'])]:
            folder = Path('experiments')/group/'evidence'
            dst = self.root/folder
            dst.mkdir(parents=True)
            for name in files:
                shutil.copyfile(ROOT/folder/name, dst/name)
        self.n = self.root/'experiments/normalized/evidence'

    def check_page(self, root):
        html = brief.render(root,STAMP)
        doc = Contents()
        doc.feed(html)
        self.assertEqual(len(doc.ids),len(set(doc.ids)))
        self.assertFalse(doc.remote)
        self.assertEqual(doc.visible,['benchmark'])
        self.assertIn('row-local',doc.ids)
        self.assertIn('row-paper-1',doc.ids)
        self.assertIn('row-paper-5',doc.ids)
        self.assertIn('https://arxiv.org/html/2611.08977v1#A4',doc.links)
        self.assertIn(brief.ARCHIVE+'#scoreboard/hybrid/exact/views',doc.links)
        self.assertIn(brief.ARCHIVE+'#program/reader',doc.links)
        for route in ['#cooperative/c6','#cooperative/repeats','#cooperative/coverage','#next']:
            self.assertIn(route,doc.links)
        self.assertNotIn('{{',html)
        self.assertNotIn('/Users/',html)
        self.assertNotIn('/lus/',html)
        return html

    def test_existing_evidence(self):
        doc = self.check_page(ROOT)
        for rate in ('89.00%', '85.73%', '87.37%', '88.27%', '94.98%', '97.68%', '99.709%'):
            self.assertIn(rate,doc)
        self.assertIn('+3.27',doc)
        self.assertIn('89.97%',doc)
        self.assertIn('88.90%',doc)
        self.assertIn('46.33',doc)
        self.assertIn('46.29',doc)
        self.assertIn('+1.07',doc)
        for label in ('4 + 4 ensemble', 'Short restarts', 'Long restarts', 'C6 specialist',
                      'Scaling &amp; runs', 'Where the 75% saving comes from'):
            self.assertIn(label,doc)
        self.assertNotIn('Two EBR models',doc)
        self.assertIn('id="row-mix"',doc)
        self.assertIn('id="row-split"',doc)
        self.assertIn('145</td>',doc)
        self.assertIn('90</td><td>272',doc)
        self.assertIn('26 repeats became valid routes',doc)
        self.assertIn('5 valid routes became repeats',doc)
        self.assertIn('Training curves',doc)

    def test_coverage_without_score_and_status(self):
        doc = self.check_page(self.root)
        self.assertNotIn('id="matched"',doc)
        self.assertNotIn('Isambard job snapshot',doc)
        self.assertEqual(doc.count('data-metric="strict"'),2)
        self.assertEqual(doc.count('data-metric="exact"'),2)
        self.assertIn('See the test plan',doc)

    def test_training_is_separate(self):
        jobs = [dict(arm='fold0', id='789', step=172, target=50000, state='RUNNING',
                     minutes=540, seconds=100, eta_minutes=188.5),
                dict(arm='mix', id='456', step=0, target=0, state='PENDING',
                     minutes=120, seconds=0, eta_minutes=None)]
        (self.n/'c7.json').write_text(json.dumps(dict(checked=STAMP, jobs=jobs)))
        doc = self.check_page(self.root)
        self.assertIn('172 / 50,000', doc)
        self.assertIn('MIX1 · solver mix', doc)
        self.assertIn('Pending',doc)
        self.assertNotIn('id="matched"',doc)

    def test_width_progress_and_completed_roles(self):
        actual = self.check_page(ROOT)
        self.assertIn('id="c7-results"',actual)
        self.assertIn('Can one solver learn two search strategies?',actual)
        self.assertIn('id="c8-results"', actual)
        self.assertLess(actual.index('id="c8-results"'), actual.index('id="w1-board"'))
        self.assertIn('C8 missed the full success criterion.', actual)
        self.assertNotIn('Latest evaluation · W1', actual)
        self.assertNotIn('Check C8 training progress', actual)
        self.assertIn('32 pairs',actual)
        self.assertIn('href="#w1"', actual)
        self.assertIn('90.38%', actual)
        self.assertIn('90.98%', actual)
        board = actual.split('id="w1-board"', 1)[1].split('Earlier benchmarks',1)[0]
        self.assertEqual(board.count('id="row-w1-'), 9)
        for rate in ('90.38%', '90.98%', '97.43%', '98.16%', '95.54%'):
            self.assertIn(rate, board)
        self.assertIn('470 missed opportunities',board)
        self.assertIn('4 A + 4 B', board)
        self.assertIn('8 from A', board)
        self.assertNotIn('89.97%',board)
        self.assertLess(actual.index('id="w1-board"'),actual.index('id="row-mix"'))
        jobs = [dict(arm='seed17',id='101',step=3,total=10,target=10,state='RUNNING',
                     minutes=540,seconds=126,eta_minutes=4.8,stage='collect'),
                dict(arm='score',id='104',step=0,total=0,target=0,state='PENDING',
                     minutes=240,seconds=0,eta_minutes=None,stage='queued')]
        (self.n/'width.json').write_text(json.dumps(dict(checked=STAMP, jobs=jobs)))
        doc = self.check_page(self.root)
        self.assertIn('3 / 10 checkpoints',doc)
        self.assertIn('Queued after fits',doc)
        self.assertNotIn('id="c7-results"',doc)

    def test_c9_progress_is_separate_from_c8_result(self):
        jobs = [dict(arm=arm,id=str(100+i),step=50,total=50000,target=50000,state='RUNNING',
                     minutes=540,seconds=126,eta_minutes=150,stage='train')
                for i,arm in enumerate(('split17','split53','split107','tied17'))]
        jobs.append(dict(arm='score',id='111',step=0,total=0,target=0,state='PENDING',
                         minutes=240,seconds=0,eta_minutes=None,stage='queued'))
        (self.n/'c9.json').write_text(json.dumps(dict(checked=STAMP, jobs=jobs)))
        doc = self.check_page(self.root)
        for label in ('C9 · Do two roles', 'Two roles · seed 107','Shared control · seed 17',
                      '50 / 50,000 updates','C9 evaluation','Queued after fits','64 independent rows'):
            self.assertIn(label,doc)
        self.assertNotIn('id="c8-results"',doc)

    def test_c10_plan_and_snapshot_take_priority(self):
        jobs = [dict(arm=arm,id=str(100+i),tag='c10fit1',step=5000,total=50000,target=50000,
                     state='RUNNING',minutes=540,seconds=126,eta_minutes=150,stage='train')
                for i,arm in enumerate(('static','board','codes','slots'))]
        jobs.append(dict(arm='score',tag='c10score1',id='111',step=0,total=0,target=0,state='PENDING',
                         minutes=240,seconds=0,eta_minutes=None,stage='queued'))
        (self.n/'c9.json').write_text(json.dumps(dict(checked=STAMP, jobs=[])))
        path = self.n/'c10.json'
        path.write_text(json.dumps(dict(checked=STAMP, jobs=jobs)))
        doc = self.check_page(self.root)
        for label in ('C10 · Can new attempts', 'Static · one query', 'Codes · four queries',
                      'Board · one query + maze', 'Slots · four queries + maze',
                      '5,000 / 50,000 updates', 'Fitting generator', 'C10 evaluation', 'Queued after fits',
                      'steps 7 and 21', 'seed 17', 'retrieval', 'c10-plan', 'c10-metrics'):
            self.assertIn(label.lower(),doc.lower())
        self.assertNotIn('id="c9-results"',doc)
        self.assertNotIn('id="c10-results"',doc)
        jobs[-1].update(state='RUNNING',stage='predict',step=2,target=9,total=9)
        path.write_text(json.dumps(dict(checked=STAMP, jobs=jobs)))
        self.assertIn('2 / 9 batches',self.check_page(self.root))

    def test_c11_has_own_plan_and_keeps_c10_details(self):
        jobs = [dict(arm=arm,id=str(i+1),stage='train',step=100,total=8000,target=8000,
                     state='RUNNING',minutes=540,seconds=140,eta_minutes=155)
                for i,arm in enumerate(('solo','solo_team','peer','peer_team'))]
        jobs.append(dict(arm='score',id='5',step=0,target=0,state='PENDING',stage='queued',
                         minutes=300,seconds=0,eta_minutes=None))
        (self.n/'c10.json').write_text(json.dumps(dict(checked=STAMP, jobs=[])))
        path = self.n/'c11.json'
        path.write_text(json.dumps(dict(checked=STAMP, jobs=jobs)))
        doc = self.check_page(self.root)
        for label in ('C11 · Can four attempts', 'Peer Team · maze + predictions', 'Solo Team · maze only',
                      '100 / 8,000 updates', 'C11 evaluation', 'Queued after fits', '9,000 decisions',
                      'c11-plan', 'c11-training', 'c11-metrics', 'c11-next', 'c10-study', 'c10-plan'):
            self.assertIn(label,doc)
        self.assertNotIn('id="c11-results"',doc)
        jobs[-1].update(state='RUNNING',stage='predict',step=2,target=567)
        path.write_text(json.dumps(dict(checked=STAMP, jobs=jobs)))
        self.assertIn('2 / 567 batches',self.check_page(self.root))

    def test_retry_screen_and_stale_status(self):
        src = ROOT/'experiments/normalized/evidence'
        dest = self.n/'c9_matched.json'
        shutil.copyfile(src/'c9_matched.json', dest)
        self.assertIn('704 / 1,440', brief.matched_retries(self.root))
        data = json.loads(dest.read_text())
        data['one_screen']['same'] += 1
        dest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'matched retries'):
            brief.matched_retries(self.root)
        job = dict(id='1', arm='solo', state='RUNNING', minutes=540, seconds=100,
                   stage='train', target=8000, step=400, eta_minutes=120)
        (self.n/'c11.json').write_text(json.dumps(dict(checked=brief.LAST_PRE_BREAK_CHECK, jobs=[job])))
        archived = brief.fit_status(self.root)
        self.assertIn('remain unverified', archived)
        self.assertNotIn('min left', archived)

    def test_strict_first_and_conditional_reader_rates(self):
        actual = self.check_page(ROOT)
        for study, key, text in [('c9', 'mix', '16,518 of 17,441 (94.71%)'),
                                  ('c8', 'split_pair-mix', '5,702 of 5,875 (97.06%)')]:
            page = actual.split(f'id="{study}-results"',1)[1]
            self.assertLess(page.index('Strict<br>found'),page.index('Exact<br>found'))
            row = page.split(f'id="row-{study}-{key}"',1)[1].split('</details>',1)[0]
            self.assertIn('Strict retrieval when available',row)
            self.assertIn(text,row)

    def test_matched_after_scoring_and_receipt_rejection(self):
        obj = simulated_mix(self.n)
        (self.n/'mix.json').write_text(json.dumps(obj))
        doc = self.check_page(self.root)
        self.assertIn('id="matched"',doc)
        self.assertIn('href="#mix1"',doc)
        self.assertIn('met the planned threshold',doc)
        self.assertIn('76.00%',doc)
        self.assertIn('44.50',doc)
        self.assertNotIn('See the test plan',doc)
        obj['deployment']['fits'][0]['solver'] = 'mismatched'
        (self.n/'mix.json').write_text(json.dumps(obj))
        with self.assertRaisesRegex(ValueError,'weights'):
            brief.render(self.root,STAMP)

    def test_invalid_frozen_result(self):
        data = json.loads((self.n/'score.json').read_text())
        data['rows'][0]['by_seed'][0]['counts']['exact'] += 1
        (self.n/'score.json').write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'seed counts'):
            brief.render(self.root,STAMP)

    @unittest.skipUnless(shutil.which('node'), 'node unavailable')
    def test_offline_navigation(self):
        # Exercise the actual inline script using the few DOM methods it needs.
        program = (brief.HERE/'brief.js').read_text()
        code = (brief.HERE/'brief_nav_test.js').read_text()
        subprocess.run(['node','-e',code.replace('/* APP */',program)],check=True)
