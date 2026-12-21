"""Prevent the paper dashboard from upgrading an unverified result or a follow-up."""
from copy import deepcopy
import unittest

from .build import ROOT
from .robust import read_robust, validate_robust


class RobustNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=read_robust(ROOT)

    def test_decisions_are_from_adjusted_intervals(self):
        d=deepcopy(self.data)
        validate_robust(d)
        row=d["fresh"]["pairs"][3]
        self.assertEqual(row["trials"],3*16384)
        self.assertEqual(row["clusters"],256)
        self.assertAlmostEqual(row["delta_pp"],100*(120-77)/(3*16384))
        self.assertEqual(row["status"],"supported")
        row["ci_adjusted_pp"][0]=0
        with self.assertRaises(AssertionError):
            validate_robust(d)

    def test_only_completed_scores(self):
        d=deepcopy(self.data)
        next(j for j in d["jobs"] if j["group"]=="official")["state"]="RUNNING"
        with self.assertRaises(AssertionError):
            validate_robust(d)

    def test_distinct_benchmark_and_replication(self):
        d=self.data
        self.assertEqual(d["fresh"]["n"],16384)
        self.assertEqual(d["official"]["n"],32768)
        self.assertEqual(d["subgroups"]["n"],422786)
        self.assertTrue(all(not row.get("status") for row in d["official"]["pairs"]))
        self.assertEqual(d["official"]["changed"],{"serial":0,"uncertainty":0})
        self.assertTrue(all(row["total_steps"]==26 for row in d["fresh"]["groups"].values()))

    def test_content_is_exploratory(self):
        d=deepcopy(self.data)
        study=d["fresh"]["content"]
        self.assertTrue(study["exploratory"])
        for r in study["rows"]:
            self.assertIsNone(r["perfect"]["ci_adjusted_pp"])
        study["rows"][0]["available"]+=0.1
        with self.assertRaises(AssertionError):
            validate_robust(d)

    def test_strict_success_and_reference_agreement(self):
        maze=self.data["maze"]
        natural=maze["natural"]
        by_id={r["id"]:r for r in natural["rows"]}
        full=by_id["continued_full"]
        self.assertEqual(full["total"],6144)
        self.assertEqual(full["counts"]["strict"],6056)
        self.assertEqual(full["counts"]["exact"],5746)
        self.assertAlmostEqual(natural["available_pct"]["strict"],100*6057/6144)
        self.assertEqual(by_id["continued_gain"]["total_steps"],651)
        self.assertEqual(by_id["continued_gain"]["counts"]["strict"],6056)
        self.assertTrue(all(r["strict"]==r["exact"] for r in maze["induced_unique"]["rows"]))
        for row in natural["pairs"]:
            if row["a"]=="continued_gain" and row["b"]=="continued_full" and row["metric"]=="strict":
                self.assertEqual((row["gains"],row["losses"]),(0,0))
                self.assertEqual(row["ci95_pp"],[None,None])

    def test_puzzle_level_results(self):
        d=self.data
        primary=[r for group in (d["fresh"],d["maze"]["natural"])
                 for r in group["pairs"] if "status" in r]
        self.assertEqual(len(primary),6)
        for row,inf in zip(primary,d["influence"],strict=True):
            self.assertEqual((row["a"],row["b"]),(inf["a"],inf["b"]))
            self.assertAlmostEqual(row["delta_pp"],inf["change_pp"])
            self.assertEqual(row["gains"]-row["losses"],inf["net_decisions"])
            self.assertEqual(inf["more"]+inf["fewer"]+inf["same"],inf["puzzles"])
