"""Tests of published outcomes only. No neural forward passes."""
import numpy as np
import pytest
from xml.etree import ElementTree

from . import plot
from .report import SEEDS, HERE, E, read, load, rebuild, name, row, N, END, GROUPS, PAIRS
from .evaluate import charges


@pytest.fixture(scope="module")
def all_waves():
    return load()[0]


def test_reproduction():
    assert rebuild()==read(E/"report.json")


def test_final_pairing_and_selection(all_waves):
    r = read(E/"report.json")
    draws = np.random.default_rng(19219).integers(0,80,(10000,80))
    mult = np.array([np.bincount(v,minlength=80) for v in draws])
    for key,stat in r["final"].items():
        a,b = key.split("/")
        delta = np.zeros(80,dtype=np.int64)
        for i,s in enumerate(SEEDS):
            def get(k):
                return np.array([row(w,name(k,s))["correct"] for w in all_waves])
            x,y = get(a),get(b)
            assert x.shape==y.shape==(80,1024)
            assert int(x.sum())==r["summary"][a]["final"][i]
            assert int(y.sum())==r["summary"][b]["final"][i]
            assert (x>y).sum()==stat["wins"][i] and (y>x).sum()==stat["losses"][i]
            assert x.sum()-y.sum()==stat["net"][i]
            delta += x.sum(1)-y.sum(1)
        assert np.isclose(100*delta.sum()/(3*N),stat["pp"])
        if key in ("keep/paired","keep/base","keep/live","keep/proxy","keep/guesses"):
            ci = np.quantile(100*(mult@delta)/(3*N),[.025,.975])
            np.testing.assert_allclose(ci,stat["ci"],rtol=0,atol=1.e-12)
        assert stat["positive"]==(min(stat["net"])>0 and stat["ci"][0]>0)
    assert r["gates"]["primary"]==all(r["final"][key]["positive"] for key in ("keep/paired","keep/base"))


def test_displaced_purchase(all_waves):
    report = read(E/"report.json")
    for a,b in PAIRS:
        summary = report["direct"][a+"/"+b]
        for i,s in enumerate(SEEDS):
            wins = loss = paid = 0
            for w in all_waves:
                u,v = [row(w,name(k,s)) for k in (a,b)]
                assert u["proposal"]==v["proposal"]
                recipients = [j for j,t in enumerate(u["work"]) if t>=END]
                if not recipients:
                    assert u["late"] is v["late"] is None
                    continue
                x,y = u["late"],v["late"]
                assert x["ids"]==y["ids"]==recipients and x["prior"]==y["prior"]
                for m,n in zip(x["exact"],y["exact"],strict=True):
                    wins += any(m) and not any(n)
                    loss += any(n) and not any(m)
                paid += len(recipients)
            assert paid==summary["visits"][i]
            assert wins==summary["hit"]["wins"][i]
            assert loss==summary["hit"]["losses"][i]
            assert (summary["recipient_wins"][i]+summary["outside_wins"][i]
                    == report["final"][a+"/"+b]["wins"][i])
            assert (summary["recipient_losses"][i]+summary["outside_losses"][i]
                    == report["final"][a+"/"+b]["losses"][i])


def test_charged_actions_and_memory(all_waves):
    r = read(E/"report.json")
    for w in all_waves:
        first = w["joint"]["first"]
        late = len(w["joint"]["ids"])
        for k in ("paired-101","keep-101","live-101","proxy-101","base"):
            t = w["timing"][k]["charges"]
            assert t["correction"]==(0 if k=="base" else late)
            assert t["prior"]==first+late
            assert bool(t["saved_state_bytes"])==(k in ("keep-101","proxy-101"))
        for k in ("base","rotate","reverse-101"):
            v = row(w,k)
            extra = sum(n>=66 for n in v["work"])
            t = charges(v["work"],k)
            assert t["prior"]==first+late+int(k=="rotate")*extra
            assert t["correction"]==int(k=="reverse-101")*extra
    for k,t in r["timing"].items():
        group = k.split("-")[0]
        assert t["correct"]==r["summary"][group]["final"][0]
        assert t["active"]==r["summary"][group]["work"][0]<=t["steps"]


def test_graphics():
    r = read(E/"report.json")
    for fn in (plot.comparison,plot.performance):
        text = fn(r)
        assert ElementTree.fromstring(text).tag.endswith("svg")
        assert text==(HERE/(fn.__name__+".svg")).read_text()
