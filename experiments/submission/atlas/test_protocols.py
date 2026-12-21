"""Cross-check protocol labels, publication sources and disabled score placeholders."""
import copy
import unittest

from .build import collect, validate
from .official import validate_groups


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = collect()
        cls.by_id = {s["id"]: s for s in cls.data["studies"]}
        cls.official = cls.data["official"]
        cls.papers = {p["id"]: p for p in cls.data["published"]}

    def test_registered_comparators(self):
        for study in self.data["studies"]:
            self.assertNotEqual(study["guide"]["reference"], study["guide"]["test"])
            for component in study["stages"]:
                source = self.data["stages"][component]["link"]
                self.assertIn(source, study["sources"].values())
        self.assertEqual(self.by_id["mixed"]["primary"], ["mixed", "two"])
        self.assertEqual(self.by_id["budget"]["stages"], ["release", "continued", "noenergy", "editor", "longer"])
        self.assertIn("from random weights", self.by_id["budget"]["guide"]["baseline"])
        self.assertIn("third-party", self.data["stages"]["trm"]["origin"])

    def test_paper_scores_have_distinct_endpoint_and_provenance(self):
        self.assertGreaterEqual(len(self.papers), 34)
        for key, record in self.papers.items():
            self.assertEqual(key, record["id"])
            self.assertTrue(0 <= float(record["score"].removesuffix("%")) <= 100)
            self.assertTrue(record["url"].startswith("https://arxiv.org/"))
            for k in ("train", "schedule", "inference", "metric", "test", "locator", "source", "caveat"):
                self.assertTrue(record[k].strip())
        self.assertEqual(self.papers["ebr-maze-path-5x16"]["score"], "94.77%")
        self.assertEqual(self.papers["ebr-maze-exact-5x16"]["score"], "88.27%")
        self.assertEqual(self.papers["trm-mlp-sudoku"]["score"], "87.4%")
        self.assertEqual(self.papers["frm-maze-mean"]["dataset"], "Maze-Unique")
        self.assertIn("1,000", self.papers["frm-sudoku-mean"]["test"])
        self.assertIn("39", self.papers["infiloop-sdk"]["inference"])

    def test_official_counts_and_work(self):
        groups = {g["id"]:g for g in self.official["groups"]}
        archive = {r["id"]:r for r in groups["history"]["rows"]}
        self.assertEqual(archive["history_serial"]["exact"], 88.85)
        self.assertEqual(archive["history_serial"]["total_steps"], 1680)
        self.assertEqual(archive["history_serial"]["depth"], 336)
        self.assertAlmostEqual(archive["history_serial"]["ms"], 216.170, places=3)
        self.assertEqual(groups["sudoku"]["n"], 422786)
        self.assertEqual(len(groups["sudoku"]["rows"]), 5)
        for row in groups["sudoku"]["rows"]:
            self.assertEqual(row["module_calls"], 21 * row["total_steps"])
        self.assertEqual(groups["maze"]["n"], 1000)
        self.assertEqual(len(groups["maze"]["rows"]), 14)
        self.assertEqual(len(groups["editor"]["rows"]), 5)
        self.assertTrue(all(g["source"] in self.data["hashes"] for g in groups.values()))

    def test_official_maze_comparisons(self):
        maze = next(g for g in self.official["groups"] if g["id"]=="maze")
        rows = {r["id"]:r for r in maze["rows"]}
        self.assertEqual(rows["release_five"]["exact"], 88.95)
        self.assertEqual(rows["continued_full"]["exact"], 93.0)
        self.assertEqual(rows["continued_gain"]["total_steps"], 650.496)
        self.assertEqual(rows["continued_gain"]["counts"]["exact"], 1859)
        self.assertEqual(rows["mixed"]["strict"], 98.65)
        for row in rows.values():
            self.assertLessEqual(row["exact"], row["strict"])
            self.assertLessEqual(row["strict"], row["shortest"])
        for c in maze["pairs"]:
            self.assertAlmostEqual((c["gains"]-c["losses"])/20, c["delta_pp"])
            self.assertEqual(c["resampling_unit"], "batch" if "continued_gain" in (c["a"],c["b"]) else "maze")
            self.assertTrue(c["low"] is None or c["low"] <= c["high"])

    def test_official_sudoku_comparisons(self):
        sdk = next(g for g in self.official["groups"] if g["id"]=="sudoku")
        self.assertEqual(len(sdk["jobs"]), 3)
        rows = {r["id"]:r for r in sdk["rows"]}
        self.assertEqual(rows["serial16"]["count"], 358257)
        self.assertEqual(rows["serial26"]["count"], 368061)
        self.assertEqual(rows["hybrid"]["count"], 380719)
        self.assertTrue(rows["hybrid"]["uses_symmetry"])
        self.assertFalse(rows["uncertainty"]["uses_symmetry"])
        for c in sdk["pairs"]:
            a,b = rows[c["a"]],rows[c["b"]]
            self.assertEqual(a["count"]-b["count"],c["wins"]-c["losses"])
        self.assertEqual(rows["hybrid"]["depth"], 11)
        self.assertEqual(rows["hybrid"]["module_calls"], 546)

    def test_official_editor_comparisons(self):
        group = next(g for g in self.official["groups"] if g["id"]=="editor")
        rows = {r["id"]:r for r in group["rows"]}
        self.assertEqual(rows["width8"]["exact"], 91.8)
        self.assertEqual(rows["private_16000"]["exact"], 92.35)
        self.assertEqual(rows["paired_16000"]["exact"], 92.2)
        self.assertEqual(rows["private_16000"]["strict"], 98.0)
        self.assertEqual(rows["paired_16000"]["strict"], 98.0)
        for key,row in rows.items():
            self.assertEqual(row["total_steps"], 336)
            self.assertEqual(row["editor_worker_rounds"], 0 if key=="width8" else 16)
        self.assertEqual(len(group["pairs"]),30)
        self.assertEqual(sum(not p.get("exploratory") for p in group["pairs"]),24)

    def test_reject_incomplete_receipts(self):
        board = copy.deepcopy(self.official)
        group = next(g for g in board["groups"] if g["id"]=="history")
        group["rows"][0]["ms"] = None
        with self.assertRaises(AssertionError):
            validate_groups(board)
        data = copy.deepcopy(self.data)
        data["studies"][0]["guide"]["reference"] = ""
        with self.assertRaises(AssertionError):
            validate(data)


if __name__ == "__main__":
    unittest.main()
