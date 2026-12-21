"""Regression checks for the reader, independent of GPU and network access."""
import copy
from html.parser import HTMLParser
import json
import unittest

from .build import collect, render, validate


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.remote = []
        self.ids = []
        self.in_data = False
        self.payload = ""

    def handle_starttag(self, tag, attrs):
        info = dict(attrs)
        if "id" in info:
            self.ids.append(info["id"])
        if tag in {"link", "script", "iframe", "img"} and ("src" in info or "href" in info):
            self.remote.append(info)
        if tag == "script":
            self.in_data = info.get("id") == "data"

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_data = False

    def handle_data(self, text):
        if self.in_data:
            self.payload += text


class NotebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = collect()
        cls.by_id = {s["id"]: s for s in cls.data["studies"]}

    def test_self_contained_even_with_inline_text(self):
        data = copy.deepcopy(self.data)
        injected = "</script><img src='nonexistent'>"
        data["plans"][0]["why"] += injected
        stamp = "2026-12-21 07:05"
        html = render(data, stamp)
        page = Page()
        page.feed(html)
        self.assertNotIn(injected, html)
        self.assertEqual(page.remote, [])
        self.assertEqual(len(page.ids), len(set(page.ids)))
        self.assertEqual(json.loads(page.payload), dict(data, stamp=stamp))
        self.assertEqual(render(data, stamp), html)

    def test_ledger(self):
        jobs = self.data["jobs"]
        totals = self.data["totals"]
        self.assertEqual(len(jobs), totals["job_count"])
        self.assertEqual(sum(j["state"] == "COMPLETED" for j in jobs), totals["completed"])
        self.assertLessEqual(len(totals["active"]), 5)
        self.assertLessEqual(max(j["limit"] for j in jobs), 600)
        prior = {j["id"] for j in self.data["prior"]}
        self.assertFalse(prior.intersection(j["id"] for j in jobs))
        self.assertEqual(prior, set(self.by_id["reader"]["jobs"]))

    def test_full_depth_matches_the_saved_replay(self):
        study = self.by_id["baseline"]
        m = {r["id"]: r for r in study["rows"]}
        self.assertEqual(study["primary"], ["continued_full", "continued_mode"])
        self.assertAlmostEqual(m["continued_full"]["strict"], 98.625, places=3)
        self.assertAlmostEqual(m["released_terminal"]["strict"], 96.191, places=3)
        self.assertAlmostEqual(m["continued_mode"]["strict"], 97.406, places=3)
        self.assertEqual(m["continued_full"]["total"] - m["continued_full"]["count"], 901)

    def test_longer_training_versus_revision(self):
        s = self.by_id["budget"]
        self.assertEqual(s["primary"], ["mean16000", "mean8000"])
        c = next(c for c in s["comparisons"] if (c["a"], c["b"]) == ("private_16000", "width8"))
        self.assertEqual((c["wins"], c["losses"]), (335, 0))
        self.assertAlmostEqual(c["delta"], 1.022, places=3)
        self.assertAlmostEqual(s["comparisons"][0]["delta"], .255, places=3)
        self.assertTrue(all(r.get("ms") is None for r in s["rows"]))

    def test_registered_frontier_uses_correct_intervals(self):
        study = self.by_id["frontier"]
        p, risk, w16, w18 = study["comparisons"][:4]
        self.assertEqual(study["primary"], ["gain", "full"])
        self.assertEqual((p["wins"], p["losses"]), (4, 5))
        self.assertEqual(p["level"], 95)
        self.assertGreater(p["low"], -.1)
        self.assertEqual(risk["low"], 0)
        self.assertGreater(risk["nominal_low"], 0)
        for t in (risk, w16, w18):
            self.assertAlmostEqual(t["level"], 100-5/3)
        for t in (w16, w18):
            self.assertGreater(t["low"], 0)

    def test_one_source_exploration_stays_separate(self):
        s = self.by_id["hints"]
        self.assertEqual(s["primary"], ["paired", "private"])
        primary = s["comparisons"][0]
        self.assertLess(primary["low"], 0)
        self.assertGreater(primary["high"], 0)
        self.assertEqual(s["status"], "Unsupported")
        c = next(c for c in s["comparisons"] if c["a"] == "single" and c["b"] == "private")
        self.assertTrue(c["exploratory"])
        self.assertEqual((c["wins"], c["losses"]), (177, 102))
        self.assertAlmostEqual(c["delta"], .229, places=3)
        self.assertEqual(c["conditional"]["gains"]-c["conditional"]["losses"], 77)
        single = next(r for r in s["rows"] if r["id"] == "single")
        self.assertAlmostEqual(single["strict"], 98.654, places=3)
        self.assertEqual(single["extra"]["Recovered after those failures"], 726)

    def test_starting_state_tie_is_paired(self):
        study = self.by_id["initial"]
        self.assertEqual(study["primary"], ["paired", "single"])
        self.assertEqual(study["status"], "Unsupported")
        c = study["comparisons"][0]
        self.assertEqual((c["wins"], c["losses"]), (65, 65))
        self.assertEqual(c["seeds"], [0., 0.])
        self.assertEqual(study["rows"][0]["extra"]["Recovered after those failures"], 327)
        self.assertFalse(any(r["id"] == "simultaneous" for r in study["rows"]))

    def test_only_completed_pairs_get_results(self):
        for s in self.data["studies"]:
            self.assertEqual(bool(s["rows"]), bool(s["comparisons"]))
            self.assertEqual(bool(s["rows"]), s["status"] != "Running")
            self.assertTrue(s["jobs"])
            self.assertTrue(set(s["sources"].values()) <= self.data["hashes"].keys())
            for r in s["rows"]:
                self.assertIsInstance(r["detail"], str)
                if r.get("available") is not None and r.get("total"):
                    n = r["available"] * r["total"] / 100
                    self.assertAlmostEqual(n, round(n), places=3)

    def test_validation_detects_inconsistent_data(self):
        for field in ("delta", "available", "terms", "primary"):
            data = copy.deepcopy(self.data)
            study = data["studies"][0]
            if field == "delta":
                study["comparisons"][0][field] += 1
            if field == "available":
                study["rows"][0][field] = 0
            if field == "terms":
                study[field].append("missing")
            if field == "primary":
                study[field] = study[field][::-1]
            with self.assertRaises(AssertionError):
                validate(data)


if __name__ == "__main__":
    unittest.main()
