from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import analyze as a
from . import cohort, sudoku_stage


class Analysis(unittest.TestCase):
    def test_equal_per_puzzle_weight(self):
        y = np.zeros((3,64*8),dtype=np.int8)
        y[:,:64*3] = 1
        strata = np.repeat([0,1],256)
        row = a.estimate(y,strata,True)
        self.assertEqual(row["clusters"],8)
        self.assertEqual(row["delta_pp"],37.5)
        self.assertLessEqual(row["ci_adjusted_pp"][1],50)
        self.assertEqual(row["status"],"supported")
        self.assertEqual(row["ci95_pp"],a.estimate(y[:1],strata,False)["ci95_pp"])
        reverse = a.estimate(-y,strata,True)
        self.assertEqual(reverse["status"],"reversed")
        y[2] = 0
        row = a.estimate(y,strata,True)
        self.assertGreater(row["ci_adjusted_pp"][0],0)
        self.assertEqual(row["status"],"unresolved")

    def test_no_variation(self):
        row=a.estimate(np.zeros((1,128)),np.zeros(128),True)
        self.assertEqual(row["ci_adjusted_pp"],[None,None])
        self.assertEqual(row["status"],"unresolved")
        with self.assertRaises(ValueError):
            a.estimate(np.zeros((1,65)),np.zeros(65),False)

    def test_deterministic_and_random_comparison(self):
        x=np.tile(np.arange(64)<10,10)
        data={"uncertainty":x, **{"random"+str(j):np.zeros_like(x) for j in range(3)}}
        pair=a.contrast(data,data,np.zeros(640),"uncertainty","random",False)
        self.assertEqual(pair["gains"],300)
        self.assertEqual(pair["trials"],1920)
        self.assertEqual(pair["delta_pp"],pair["availability_pp"])
        self.assertEqual(pair["clusters"],10)

    def test_artifacts(self):
        import json
        with TemporaryDirectory() as folder:
            sudoku_stage.stage(Path(folder)/"dest")
        meta=json.loads((a.OUT/"cohort.json").read_text())
        self.assertEqual(meta["generator"],a.sha(a.HERE/"robust.cpp"))
        self.assertEqual(meta["selector"],a.sha(a.HERE/"cohort.py"))
        self.assertEqual(sum(r["stalled"] for r in meta["strata"]),16384)
        self.assertEqual(a.sha(a.HERE/"PLAN.md"),"31927fea4fc7a61ad63a0174cef2e418164de6fb574a2d9f531b52ee66ceceef")

    def test_singles(self):
        seed=np.array([[(r*3+r//3+c)%9+1 for c in range(9)] for r in range(9)])
        easy=seed.ravel().copy()
        easy[[3,44,55,72]]=0
        self.assertEqual(cohort.unresolved(np.stack([easy,np.zeros_like(easy)])).tolist(),[0,81])
