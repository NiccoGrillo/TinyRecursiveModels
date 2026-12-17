"""Check the published numbers by directly choosing columns of the outcome table."""
import numpy as np
from .report import FILES, fits, measurements, read


def test_replay_actual_decisions():
    report = read(FILES/"report.json")
    diagnostics = read(FILES/"diagnostics.json")
    for group,record,fit in (("original","pred","fit"),("shared","tied","shared")):
        fits(fit)
        r = measurements(record,fit)
        keep = np.logical_not(r["prior"])
        assert keep.sum()==7301 and keep.size==7356
        outcomes = np.array(r["outcome"])[keep,:, :]
        aligned, crossed = outcomes[:,4::2,:],outcomes[:,5::2,:]
        coin = .5*(aligned+crossed)
        for k,runs in r["moves"].items():
            signs = np.array([s["direction"] for s in runs])[:,keep,:,None]
            chosen = np.where(signs>0,aligned,np.where(signs<0,crossed,coin))
            metrics = report[group]["arms"][k]
            assert np.isclose(100*chosen.mean(),metrics["score"])
            assert np.allclose(100*(chosen-coin).mean((1,2,3)),metrics["over_coin"]["seed"])
            if k in diagnostics[group]["chosen"]:
                pair = np.array([s["pair"] for s in runs])[:,keep,None,None]
                bought = np.take_along_axis(chosen,pair,axis=2)
                assert np.isclose(100*bought.mean(),metrics["chosen"])
                parts = diagnostics[group]["chosen"][k]
                total = sum(np.array(parts[q]["seed"]) for q in ("menu","sites","orientation"))
                assert np.allclose(total,metrics["minus_repeat"]["seed"])
        assert all(v["swap_equal"] for v in r["equivariance"])


def test_archive_witness_and_unavailable_releases():
    r = measurements("pred","fit")
    i = r["index"].index(78)
    assert not r["prior"][i] and not r["shared"][i][-1]
    assert r["outcome"][i][-2:]==[[0,0,0],[1,1,1]]
    for k in ("joint","parent","add","mixture"):
        assert all(row["direction"][i][-1]==(1 if k=="joint" else -1) for row in r["moves"][k])
    free = np.logical_not(r["prior"])
    release = np.array(r["covered"],bool)[free,4:].reshape(-1,6,2)
    neither = ~release.any(2)
    scores = np.array(r["outcome"])[free,4:].reshape(-1,6,2,3).sum(3)
    assert neither.sum()==33568
    assert (np.diff(scores[neither],axis=1)!=0).sum()==4


def test_interaction_on_a_loss_for_both_joint_models():
    r = measurements("tied","shared")
    i = r["index"].index(971)
    assert not r["prior"][i] and not r["shared"][i][2] and r["target"][i][2]==1
    assert r["outcome"][i][8:10]==[[1,1,1],[0,0,0]]
    for k in ("joint","parent","local","local_parent","add","mixture"):
        assert all(row["direction"][i][2]==(1 if k=="local_parent" else -1) for row in r["moves"][k])
    d = read(FILES/"diagnostics.json")["explanations"]
    q = d["factorial"]
    terms = [q[k]["main"]["pp"] for k in ("joint_minus_local","local_parent_minus_parent")]
    assert np.isclose(sum(terms),read(FILES/"report.json")["contrasts"]["interaction"]["pp"])
    assert np.isclose(sum(terms),q["interaction"]["main"]["pp"])


def test_net_corrections_by_possible_impact():
    a,b = (measurements(k,f) for k,f in (("pred","fit"),("tied","shared")))
    y = np.array(b["outcome"])[:,4:,:].sum(2)
    same = y[:,::2]==y[:,1::2]
    truth = np.array(b["target"])
    keep = (truth!=0)&~np.array(b["prior"])[:,None]
    net = np.zeros_like(truth,dtype=float)
    for r,sign in ((b,1),(a,-1)):
        for policy in r["moves"]["joint"]:
            value = np.asarray(policy["direction"])
            net += sign*((value==truth)+0.5*(value==0))
    stats = read(FILES/"diagnostics.json")["explanations"]["classification"]
    for k,z in (("equal",same),("different",~same)):
        assert np.isclose(stats[k]["net"],net[keep&z].sum()/3)
        assert stats[k]["correct"]["n"]==int((keep&z).sum())
