"""Exercise the pending card without reading any frontier outcomes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .frontier import FAMILY, METHODS, PROJECT, frontier


def _fixture():
    # Identical fit counts simplify fixture arithmetic. All values are synthetic.
    hits = dict(gain=7000, full=7001, risk=6990, short=6900, wide16=6999, wide18=7001)

    def rates(n):
        p = n*100/8192
        return dict(pct=p, by_fit=[[n]*4]*2, solver_pct=[p]*2, reader_pct=[p]*4)

    metric = dict(accuracy={m: rates(n) for m, n in hits.items()},
                  available={m: rates(n+1) for m, n in hits.items()},
                  overlooked=dict.fromkeys(METHODS, 8), contrasts={})
    pairs = [("gain", m) for m in METHODS if m != "gain"]
    pairs += [("risk", "full"), ("risk", "wide16"), ("risk", "wide18"), ("full", "short"),
              ("wide16", "short"), ("wide18", "wide16")]
    secondary = {}
    for a, b in pairs:
        diff = hits[a] - hits[b]
        delta = diff*100/8192
        c = dict(change_pp=delta, low_pp=delta-.06, high_pp=delta+.06, gains=max(diff*8, 0),
                 losses=max(-diff*8, 0), solver_pp=[delta]*2, reader_pp=[delta]*4)
        if a == "gain" and b in FAMILY:
            c.update(adjusted_low_pp=delta-.08, adjusted_high_pp=delta+.08)
            secondary[b] = dict(positive_adjusted_lower=delta > .08,
                                positive_signs=delta > 0, superiority=delta > .08)
        metric["contrasts"][a+"-"+b] = c
    metric["contrasts"]["gain-replay_gain"] = {}
    t = dict(standalone={m: dict(ms_per_layout=100 if m == "full" else 50,
                                peak_bytes=200, peak_extra_bytes=10) for m in METHODS},
             speedup_vs={m: {"full": dict(speedup=2, low=1.9, high=2.1)} for m in ("gain", "risk")})
    d = dict(actual_rescues=400, actual_regressions=0, compact_changed_answers=[0]*4,
             returned_clock_counts=[32768, 0, 0])
    diag = dict(gain=d, risk=d, routing_overlap={"both": dict(n=9000)})
    return dict(solvers=[17, 53], readers=[17, 53, 79, 107], layouts=8192, batches=512, batch=16,
                continued=5, decisions=65536, test_sha="test", jobs={str(s): dict(job=str(s+100), seconds=10)
                for s in (17, 53)}, descents={k: v[1] for k, v in METHODS.items()},
                metrics=dict(strict=metric, exact=metric, shortest=metric), timing=[t, t],
                diagnostics=[diag, diag], primary=metric["contrasts"]["gain-full"],
                work_ratio=651/1344, speedup=[2, 2], gates=dict(speed=True, accuracy=True, work=True),
                efficiency_pass=True, secondary=secondary)


class FrontierTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "experiments" / PROJECT / "evidence"
        self.path.mkdir(parents=True)
        self.b = _fixture()
        (self.path/"fresh.json").write_text(json.dumps(dict(test=dict(
            seed=8056631, rows=8192, excludes=242712, sha256="test", all_tied=True))))
        (self.path/"allocation.psv").write_text(
            "JobIDRaw|JobName|State|ExitCode|ElapsedRaw|End\n"
            "117|ph-front-17|COMPLETED|0:0|10|2026-12-21T23:59:54\n"
            "153|ph-front-53|COMPLETED|0:0|10|2026-12-22T00:01:56\n")

    def build(self):
        (self.path/"report.json").write_text(json.dumps(self.b))
        return frontier(self.root)

    def test_six_live_methods_and_gated_family(self):
        card = self.build()
        json.dumps(card, allow_nan=False)
        self.assertEqual(card["status"], "Supported")
        self.assertEqual(card["date"], "2026-12-22")
        self.assertEqual(card["jobs"], ["117", "153"])
        self.assertEqual(card["primary"], ["gain", "full"])
        self.assertEqual(len(card["comparisons"]), 11)
        rows = {r["id"]: r for r in card["rows"]}
        self.assertEqual(rows.keys(), METHODS.keys())
        self.assertEqual(rows["gain"]["count"], 56000)
        self.assertEqual(rows["gain"]["ms"], 50)
        self.assertIn("Superiority established", card["comparisons"][1]["detail"])
        self.assertIn("Superiority unresolved", card["comparisons"][2]["detail"])
        for c in card["comparisons"]:
            self.assertAlmostEqual(c["delta"], rows[c["a"]]["strict"] - rows[c["b"]]["strict"])

    def test_no_promotion_when_primary_fails(self):
        for lower in (-.10, None):
            self.b["primary"]["low_pp"] = lower
            self.b["gates"]["accuracy"] = self.b["efficiency_pass"] = False
            self.b["secondary"]["risk"]["superiority"] = False
            card = self.build()
            self.assertEqual(card["status"], "Unsupported")
            self.assertIn("Descriptive only", card["comparisons"][1]["detail"])

    def test_offline_one_slot_kept_separate(self):
        acc = self.b["metrics"]["strict"]["accuracy"]
        slots = dict(study="frontier", layouts=8192, paired_batches=512,
                     base_pct=acc["short"]["pct"], full_pct=acc["full"]["pct"],
                     slots={"1": dict(gain_minus_risk=self.b["metrics"]["strict"]["contrasts"]["gain-risk"])})
        (self.path/"slots.json").write_text(json.dumps(slots))
        card = self.build()
        self.assertEqual(len(card["rows"]), 6)
        self.assertIn("one-slot replay", card["analysis"])
        slots["study"] = "discovery"
        (self.path/"slots.json").write_text(json.dumps(slots))
        with self.assertRaisesRegex(ValueError, "replay"):
            self.build()

    def test_reject_stale_job_or_decision(self):
        self.b["jobs"]["17"]["seconds"] = 20
        with self.assertRaisesRegex(ValueError, "job"):
            self.build()
        self.b["jobs"]["17"]["seconds"] = 10
        self.b["secondary"]["wide16"]["superiority"] = True
        with self.assertRaisesRegex(ValueError, "secondary"):
            self.build()
