"""Offline checks of selected checkpoints and all reported comparisons."""
import numpy as np
from experiments.symbol_pairing.report import read
from .report import FILES, HERE, SEEDS, ARMS, ledger, fits, resources, aggregate
from .selection import selected
from .steering import aggregate as steering
from .plot import figure


def test_training_ledgers():
    j,bank = ledger("bank")
    t,train = ledger("train")
    p,pilot = ledger("pilot")
    assert train[0]["models"]["pooled"]["sha"]==pilot[0]["model"]
    actual = fits(bank,train)
    assert actual["counts"]==dict(train=30999,cal=2694)
    assert actual["cal"]["rows"]==actual["counts"]["cal"]
    assert resources(dict(bank=j,train=t,pilot=p))["total"]==4139
    for v in train:
        assert set(v["models"])==set(ARMS)
        for arm,q in v["models"].items():
            assert q["params"]==19394
            assert np.isfinite(q["initial"]["ce"])
            assert q["curve"][q["selected"]-1]["ce"]<q["initial"]["ce"]


def test_selection():
    _,p = ledger("pilot")
    s = selected()
    assert s["option"]=="shift-4" and s["advance"] and len(s["rows"])==17
    assert s["rows"][s["option"]]["pooled"]==571
    assert max(r["mean"] for r in s["rows"].values())==456
    assert s["rows"]["fixed"]["mean"]==456
    assert max(r["parent"] for r in s["rows"].values())==s["baseline"]==425
    rows = p[0]["waves"]
    assert len({i for w in rows for i in w["index"]})==2694
    for i,w in enumerate(rows):
        assert len(w["answers"])==52 and w["wave"]==i
        assert all(len(v)==len(w["index"]) for v in w["answers"].values())
        assert all(1024*i<=q<1024*(i+1) for q in w["index"])


def test_all_outcomes():
    jobs = {k:ledger(k)[0] for k in ("bank","train","pilot")}
    jobs["evaluate"],tests = ledger("evaluate")
    jobs["proposal"],data = ledger("proposal")
    rows = [r for f in tests for r in f["waves"]]
    live = [r for f in data for r in f["waves"]]
    summary = read(FILES/"report.json")
    proof = read(FILES/"steering.json")
    assert resources(jobs)==proof["resources"]
    for k,v in aggregate(rows).items():
        assert v==summary[k],k
    for k,v in steering(live,rows).items():
        assert v==proof[k],k
    assert (HERE/"performance.svg").read_text()==figure(summary,proof)
    for i,s in enumerate(SEEDS):
        controls = proof["correct_contrasts"]["pooled"]
        for key in ("current","parent","mean-fixed","certain","uncertain","mean"):
            k = f"{key}-{s}" if key in ARMS else key
            a = np.array([w["policies"]["pooled-"+str(s)]["correct"] for w in live])
            b = np.array([w["policies"][k]["correct"] for w in live])
            assert controls[key]["wins"][i]==(a>b).sum()
            assert controls[key]["losses"][i]==(a<b).sum()
    assert summary["hard"]["n"]<=proof["funded"]
    for key,ex in proof["examples"].items():
        i,j = divmod(ex["index"],1024)
        scores = live[i]["policies"]
        d = scores["pooled-17"]["correct"][j]-scores["current"]["correct"][j]
        assert d==(1 if key=="gain" else -1)
        assert len(ex["sites"])==len(set(ex["sites"]))==5
        a,b = np.array(ex["digits"])
        assert (a!=b).sum()==1
        assert np.allclose(np.array(ex["original"])[0,a==b],np.array(ex["original"])[1,a==b])
    for key,ex in summary["examples"].items():
        i,j = divmod(ex["index"],1024)
        a = rows[i]["ids"].index(j)
        def ok(arm):
            return rows[i]["models"][arm+"-17"][2][a]
        if key in ("win","loss"):
            assert rows[i]["hard"][a]
            assert ok("exchange")-ok("independent")==(1 if key=="win" else -1)
        if key in ("new_digit","parent_new"):
            assert rows[i]["missing"][a]
            assert ex["answer"] not in ex["incoming"]+[ex["prior"]]
            assert ok("exchange" if key=="new_digit" else "parent")
