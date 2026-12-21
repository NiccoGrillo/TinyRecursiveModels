"""Small integration checks against the seven local, completed study reports."""
from datetime import date
import json
from pathlib import Path
from statistics import fmean
import unittest
from unittest.mock import patch

from . import earlier as atlas


ROOT = Path(__file__).resolve().parents[3]


class EarlierStudiesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        results = atlas.earlier(ROOT)
        json.dumps(results, allow_nan=False)
        cls.studies = {s["id"]: s for s in results}
        cls.rows = {s["id"]: {r["id"]: r for r in s["rows"]} for s in results}

    def test_contract(self):
        self.assertEqual(set(self.studies), {"reader", "ablations", "depth", "allocation",
                                             "transfer", "sudoku", "sudokureader"})
        for key, study in self.studies.items():
            with self.subTest(key=key):
                self.assertEqual(date.fromisoformat(study["date"]).day, 21 if key == "transfer" else 20)
                self.assertEqual(study["metric"], "strict" if study["task"] == "Maze" else "exact")
                self.assertEqual(len(self.rows[key]), len(study["rows"]))
                for path in study["sources"].values():
                    self.assertFalse(Path(path).is_absolute())
                    self.assertTrue((ROOT / path).is_file())
                for method in study["rows"]:
                    rate = method[study["metric"]]
                    self.assertAlmostEqual(rate, 100*method["count"]/method["total"])
                    if "seeds" in method:
                        self.assertAlmostEqual(rate, fmean(method["seeds"]))
                    if "available" in method:
                        self.assertGreaterEqual(method["available"], rate)
                    for text in method.get("extra", {}).values():
                        self.assertIsInstance(text, str)
                first = study["comparisons"][0]
                self.assertEqual(study["primary"], [first["a"], first["b"]])
                for pair in study["comparisons"]:
                    left, right = (self.rows[key][pair[x]] for x in ("a", "b"))
                    self.assertAlmostEqual(left[study["metric"]] - right[study["metric"]], pair["delta"])
                    if "low" in pair:
                        self.assertLessEqual(pair["low"], pair["high"])

    def test_history_then_ablations(self):
        reader = self.rows["reader"]["short"]
        reused = self.rows["ablations"]["private"]
        self.assertEqual(reader["seeds"], reused["seeds"])
        self.assertAlmostEqual(reader["strict"], 97.5860595703125)
        self.assertAlmostEqual(reader["ms"], 43.8, places=1)
        self.assertNotIn("ms", reused)
        self.assertIn("Selector only", reused["extra"])
        self.assertEqual(self.studies["ablations"]["status"], "Mixed")
        self.assertLess(self.studies["ablations"]["comparisons"][0]["low"], .4)

    def test_transfer_denominators(self):
        rows = self.rows["transfer"]
        self.assertEqual(rows["consensus"]["total"], 8192)
        self.assertEqual(rows["no_energy"]["total"], 4*8192)
        self.assertAlmostEqual(rows["no_energy"]["strict"], 99.8382568359375)
        self.assertLess(rows["no_energy"]["exact"], rows["identity"]["exact"])
        self.assertTrue(all("ms" not in row for row in rows.values()))
        pair = self.studies["transfer"]["comparisons"][0]
        self.assertEqual((pair["wins"], pair["losses"]), (792, 9))

    def test_live_and_gain_are_separate(self):
        depth, gain = (self.studies[x]["comparisons"][0] for x in ("depth", "allocation"))
        self.assertLess(depth["low"], -.1)
        self.assertEqual((gain["wins"], gain["losses"]), (7, 1))
        self.assertLess(gain["low"], 0)
        self.assertGreater(gain["high"], 0)
        self.assertNotEqual(self.rows["depth"]["full"]["strict"], self.rows["allocation"]["full"]["strict"])
        self.assertNotIn("available", self.rows["allocation"]["gain"])

    def test_sudoku_trials_and_uninformative_ties(self):
        tie = self.studies["sudokureader"]["comparisons"][0]
        self.assertEqual((tie["wins"], tie["losses"]), (0, 0))
        self.assertNotIn("low", tie)
        self.assertEqual(self.rows["sudokureader"]["grid"]["total"], 32768)
        serial = next(x for x in self.studies["sudokureader"]["comparisons"] if x["b"] == "serial26")
        self.assertEqual((serial["wins"], serial["losses"]), (798, 399))
        random = self.rows["sudoku"]["random"]
        self.assertEqual(random["total"], 3*16384)
        self.assertEqual(self.rows["sudoku"]["hybrid"]["count"], 16338)
        self.assertEqual(self.studies["sudoku"]["comparisons"][0]["wins"], 104)

    def test_reject_inconsistent_counts_or_pairing(self):
        record = atlas._read(ROOT, "history_control")
        record["metrics"]["strict"]["accuracy"]["short"]["by_fit"][0][0] -= 1
        with patch.object(atlas, "_read", return_value=record):
            with self.assertRaisesRegex(ValueError, "differs from report"):
                atlas._history(ROOT)
        record = atlas._read(ROOT, "branch_controls")
        record["overall"]["contrasts"]["uncertainty-random"]["losses"][0] += 1
        with patch.object(atlas, "_read", return_value=record):
            with self.assertRaisesRegex(ValueError, "uncertainty vs random"):
                atlas._sudoku(ROOT)


if __name__ == "__main__":
    unittest.main()
