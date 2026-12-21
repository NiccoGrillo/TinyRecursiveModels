"""Cross-check plotted points against the stored aggregate traces."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.submission.atlas import training as adapter


ROOT = Path(__file__).resolve().parents[3]


def read_rows(line):
    return [json.loads(row) for row in (ROOT / line["source"]).read_bytes().splitlines()]


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tabs = adapter.training(ROOT)

    def test_portable_and_attributed(self):
        for charts in self.tabs.values():
            self.assertTrue(charts)
            for chart in charts:
                self.assertEqual(set(chart), {"title", "description", "x", "y", "lines", "note"})
                self.assertTrue(chart["note"] and chart["title"] and chart["description"])
                self.assertTrue(1 <= len(chart["lines"]) <= 8)
                self.assertEqual(len({l["name"] for l in chart["lines"]}), len(chart["lines"]))
                for line in chart["lines"]:
                    self.assertEqual(set(line), {"name", "source", "points", "job"})
                    self.assertTrue((ROOT / line["source"]).is_file())
                    self.assertIn(line["job"], Path(line["source"]).parts)
                    steps = [x for x, _ in line["points"]]
                    self.assertEqual(steps, sorted(set(steps)))
        self.assertNotIn(str(ROOT), json.dumps(self.tabs, allow_nan=False))

    def test_generator_windows_and_development_points(self):
        for key in ("editor", "budget", "initial", "hints"):
            loss, diagnostic, natural = self.tabs[key]
            for l, d, n in zip(loss["lines"], diagnostic["lines"], natural["lines"], strict=True):
                rows = read_rows(l)
                self.assertEqual(l["points"], [[r["step"], r["loss"]] for r in rows])
                panels = [r for r in rows if "dev" in r]
                self.assertEqual(n["points"], [[r["step"], r["dev"]["rescued"] - r["dev"]["harmed"]]
                                               for r in panels])
                if key == "hints":
                    expected = [r["reserved"]["failed_rescued"] - r["reserved"]["failed_harmed"]
                                for r in panels]
                elif key == "initial":
                    expected = [r["dev"]["challenger_hits"] - r["dev"]["shadow_hits"] for r in panels]
                else:
                    expected = [r["reserved"]["available"] - (r["reserved"]["layouts"] -
                                r["reserved"]["source_empty"]) for r in panels]
                self.assertEqual(d["points"], [[r["step"], val] for r, val in zip(panels, expected)])

    def test_separate_budgets_and_complete_hints(self):
        short = self.tabs["editor"][0]["lines"]
        both = self.tabs["budget"][0]["lines"]
        self.assertEqual(short, both[:len(short)])
        self.assertEqual([line["points"][-1][0] for line in both], [8000] * 4 + [16000] * 4)
        report = json.loads((ROOT / "experiments/recovery_generator/evidence/training.json").read_bytes())
        expected = {f["job"] for group in report["fits"].values() for f in group.values()}
        self.assertEqual({line["job"] for line in self.tabs["hints"][0]["lines"]}, expected)
        self.assertLessEqual(expected, set(report["ledger"]["completed_seconds"]))

    def test_reject_incomplete_trace(self):
        rows = adapter._rows
        with patch.object(adapter, "_rows", lambda p: rows(p)[:-1]):
            with self.assertRaises(ValueError):
                adapter._generator_traces(ROOT, "recovery_generator")

    def test_allocation_uses_actual_penalty_grid(self):
        for c, key in zip(self.tabs["allocation"], ("wrong", "rescue_if_wrong"), strict=True):
            self.assertEqual(c["x"], "L2 penalty")
            for line in c["lines"]:
                p = json.loads((ROOT / line["source"]).read_bytes())
                i = p["seeds"].index(int(line["name"].split()[-1]))
                self.assertEqual(line["points"], [list(pair) for pair in zip(
                    p["penalties"], p["policies"][i][key]["heldout_nll"], strict=True)])

    def test_isolate_each_reader_in_shared_log(self):
        for key in ("reader", "ablations"):
            loss, missed = self.tabs[key]
            self.assertEqual(len(loss["lines"]), 8)
            for l, d in zip(loss["lines"], missed["lines"], strict=True):
                arm, seed = l["name"].split(" · ")
                rows = [r for r in read_rows(l) if r["seed"] == int(seed)
                        and r["arm"] == arm.lower().replace(" ", "_")]
                self.assertEqual(l["points"], [[r["step"], r["mean"][0]] for r in rows])
                self.assertEqual(d["points"], [[r["step"], r["dev"]["available"] - r["dev"]["selected"]]
                                               for r in rows if "dev" in r])


if __name__ == "__main__":
    unittest.main()
