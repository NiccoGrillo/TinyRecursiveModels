"""Verify that dashboard rows use the full public split, even for historical runs."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from .historical import historical, SOURCE


ROOT = Path(__file__).resolve().parents[2]


class HistoricalTests(unittest.TestCase):
    def test_decisions_cost_and_depth(self):
        rows = {r["id"]: r for r in historical(ROOT)}
        expected = {
            "history_released": (1758, 2000, 336, 220.886152),
            "history_serial": (1777, 2000, 336, 216.169746),
            "history_width": (3505, 4000, 272, 227.653175),
            "history_opposed": (3504, 4000, 272, 227.346661),
        }
        self.assertEqual(set(rows), set(expected))
        for key, (count, total, depth, time) in expected.items():
            row = rows[key]
            self.assertEqual((row["count"], row["total"], row["depth"]), (count, total, depth))
            self.assertEqual(row["exact"], 100 * count / total)
            self.assertEqual(row["total_steps"], 5 * 336)
            self.assertEqual(row["total"], row["puzzles"] * row["draws"] * row["fits"])
            self.assertAlmostEqual(row["ms"], time, places=6)
            self.assertTrue((ROOT / row["source"]).is_file())

    def test_exclude_808_maze_primary_and_reject_missing_fits(self):
        for issue in ("subset", "missing", "count", "timing"):
            report = json.loads((ROOT / SOURCE).read_text())
            if issue == "subset":
                report["secondary"]["retrospective"] = report["primary"]
            if issue == "missing":
                report["runs"] = [r for r in report["runs"] if r["arm"] != "released"]
            if issue == "count":
                report["secondary"]["retrospective"]["arms"]["released"]["solved_by_draw"]["0"][0] += 1
            if issue == "timing":
                next(r for r in report["runs"] if r["arm"] == "released")["five_start_points"][1]["seconds"] += 1
            read = Path.read_text
            with self.subTest(issue=issue), patch.object(
                Path, "read_text", lambda p: json.dumps(report) if p == ROOT / SOURCE else read(p)
            ):
                with self.assertRaisesRegex(ValueError, "Historical Maze-Hard"):
                    historical(ROOT)


if __name__ == "__main__":
    unittest.main()
