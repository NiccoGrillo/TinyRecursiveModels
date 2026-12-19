"""Check both the published rebuild and direct counts from raw per-board decisions."""
import gzip
import json
from xml.etree import ElementTree

import numpy as np
import pytest

from . import plot
from .diagnostics import differences
from .pathways import trace
from .report import EVIDENCE, HERE, rebuild, read


@pytest.fixture(scope="module")
def waves():
    waves = []
    for mode in range(5):
        raw = (EVIDENCE/f"evaluate-{mode}.json.gz").read_bytes()
        piece = json.loads(gzip.decompress(raw))
        assert piece["mode"]==mode and len(piece["waves"])==16
        waves += piece["waves"]
    assert [w["wave"] for w in waves]==list(range(80))
    return waves


def test_rebuild(waves):
    assert rebuild()==read(EVIDENCE/"report.json")
    assert differences(waves)==read(EVIDENCE/"diagnostics.json")
    assert trace(waves)==read(EVIDENCE/"pathways.json")


def test_direct_comparisons(waves):
    """Separate sign and intersection check without the aggregator's policy filters."""
    r = read(EVIDENCE/"report.json")
    for j,s in enumerate((101,151,211)):
        a = np.array([w["joint"]["policies"][f"paired-{s}"]["correct"] for w in waves])
        assert a.shape==(80,1024)
        assert a.sum()==r["policies"]["paired"]["final"][j]
        for k,v in r["comparisons"].items():
            f = "serial" if k=="serial" else "joint"
            group = [w[f]["policies"] for w in waves]
            key = k if k in group[0] else f"{k}-{s}"
            b = np.array([g[key]["correct"] for g in group])
            assert b.sum()==r["policies"][k]["final"][j]
            rec = v["final"]
            assert rec["wins"][j]==np.count_nonzero(a>b)
            assert rec["losses"][j]==np.count_nonzero(b>a)
            assert rec["net"][j]==int(a.sum()-b.sum())
            assert rec["n"]==81920
    good = set()
    good_hit = set()
    for k,v in r["comparisons"].items():
        if min(v["final"]["net"])>0 and v["final"]["ci"][0]>0:
            good.add(k)
            if "hit" in v and min(v["hit"]["net"])>0 and v["hit"]["ci"][0]>0:
                good_hit.add(k)
    req = {"frozen","guesses","proxy"}
    more = req|{"first","second","mean","winner"}
    identity = more|{"range","unbound","crossed"}
    assert r["gates"]==dict(primary=req<=good,two_responses=more<=good_hit,
                            identity=identity<=good_hit,interaction=(identity|{"late"})<=good_hit,
                            recommendation=(req|{"rotate","avoid","serial"})<=good)


def test_paired_interval_from_wave_totals(waves):
    # Rebuild from integer successes by wave and bootstrap multiplicities.
    r = read(EVIDENCE/"report.json")
    samples = np.random.default_rng(18181).integers(0,80,(10000,80))
    draws = np.asarray([np.bincount(v,minlength=80) for v in samples])
    delta = np.zeros((80,3),int)
    for j,w in enumerate(waves):
        p = w["joint"]["policies"]
        for s in ("101","151","211"):
            own = sum(p["paired-"+s]["correct"])
            keys = ("frozen","guesses-"+s,"proxy-"+s)
            delta[j] += [own-sum(p[k]["correct"]) for k in keys]
    mean = 100*delta.sum(0)/(81920*3)
    interval = np.quantile(100*(draws@delta)/(81920*3),[.025,.975],axis=0)
    for j,k in enumerate(("frozen","guesses","proxy")):
        d = r["comparisons"][k]["final"]
        assert np.isclose(d["pp"],mean[j],atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(d["ci"],interval[:,j],atol=1.e-12,rtol=0.)


def test_same_first_trials_and_budget(waves):
    d = read(EVIDENCE/"diagnostics.json")
    for w in waves:
        early = w["joint"]
        assert early["first"]==early["second"]==w["serial"]["first"]
        for key in ("frozen","paired-101","guesses-101","serial","rotate"):
            group = w["serial"] if key=="serial" else early
            work = np.array(group["policies"][key]["work"])
            assert work.reshape(16,64).sum(1).max()<=1024
            assert np.array_equal(np.where(work>=18)[0],group["ids"])
            billed = w["timing"][key]["charges"]
            assert billed["steps"]%64==0 and billed["steps"]>=work.sum()
            assert billed["correction"]==int("-101" in key)*len(group["ids"])
            assert billed["prior"]==(1+int(key=="rotate"))*len(group["ids"])+group["first"]
    assert d["serial_skips"]==sum(w["serial"]["policies"]["serial"]["work"].count(8) for w in waves)


def test_first_witnesses(waves):
    """Find the first positive and negative examples directly from individual rows."""
    chosen = {}
    controls = ("frozen","guesses-101","proxy-101","first-101","second-101",
                "mean-101","range-101","unbound-101","crossed-101")
    for w in waves:
        q = w["joint"]
        p = q["policies"]
        for i,u in enumerate(q["ids"]):
            if q["prior"][i] or any(row[i] for row in q["released"]):
                continue
            index = 1024*w["wave"]+u
            a = p["paired-101"]
            if a["correct"][u] and not p["frozen"]["correct"][u]:
                chosen.setdefault("gain",index)
                if (a["post"][i] and any(t[i] for t in a["exact"]) and
                    all(not p[k]["correct"][u] and not any(t[i] for t in p[k]["exact"]) for k in controls)):
                    chosen.setdefault("consequential",index)
            if not a["correct"][u] and p["frozen"]["correct"][u]:
                chosen.setdefault("loss",index)
    ex = read(EVIDENCE/"report.json")["examples"]
    assert chosen=={k:v["index"] for k,v in ex.items()}
    for k,v in ex.items():
        w,u = divmod(v["index"],1024)
        group = waves[w]["joint"]
        i = group["ids"].index(u)
        assert [dict(p)[v["pivot"]] for p in v["early"]]==v["digits"]
        for arm,correct in v["final"].items():
            assert correct==group["policies"][arm]["correct"][u]
            assert v["immediate"][arm]==group["policies"][arm]["post"][i]


def test_early_stop_and_serial(waves):
    paths = read(EVIDENCE/"pathways.json")
    summary = read(EVIDENCE/"report.json")
    raw = paths["serial"]
    assert raw["spent"]+raw["net_saved"]==raw["saved"]==2*raw["skips"]
    assert raw["winning_pairs"]+raw["winning_blocks"]==raw["wins"]
    assert raw["wins"]-raw["losses"]==raw["after"]-raw["before"]
    assert sum(raw["additional_steps"].values())==raw["recipients"]
    for k,v in paths["policies"].items():
        work = 0
        total = 0
        group = "serial" if k=="serial" else "joint"
        for w in waves:
            part = w[group]
            rows = part["policies"]
            d = rows[k] if k in rows else rows[k+"-101"]
            work += sum(min(n,18) for n in d["work"])
            total += sum(t for t,n in zip(d["correct"],d["work"],strict=True) if n<18)+sum(d["post"])
        assert work==v["cost"]["active"] and total==v["stopped"][0]
        if "transitions" in v:
            matrix = np.asarray(v["transitions"]["summed"])
            assert matrix.sum()==3*summary["counts"]["hard"]
            assert matrix[2].sum()-matrix[1].sum()==sum(summary["comparisons"][k]["post"]["net"])
            assert matrix[:,2].sum()-matrix[:,1].sum()==sum(summary["comparisons"][k]["correct"]["net"])


def test_charts():
    r = read(EVIDENCE/"report.json")
    assert set(dict(plot.RIVALS))==set(r["comparisons"])
    for fn in (plot.differences,plot.performance):
        raw = fn(r)
        assert ElementTree.fromstring(raw).tag.endswith("svg")
        assert raw==(HERE/(fn.__name__+".svg")).read_text()
