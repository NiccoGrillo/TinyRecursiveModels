"""Tests on descriptors, choices and complete outcomes without running a model."""
import numpy as np
from .report import FILES, HERE, SEEDS, SIZE, WIDTH, WAVES, N, estimate, read, membership, parts, validate


def test_new_membership():
    assert len(membership())==49152


def test_example():
    ex = read(FILES/"example.json")
    root = HERE.parent/"symbol_pairing"
    r = read(root/"evidence/tied-0.json.gz")
    i = r["index"].index(ex["row_index"])
    assert read(root/"ids.json.gz")[ex["row_index"]].startswith("52f87691d7f34730")
    assert ex["initial_digits"]==[5,9] and ex["initial_site"]==4
    assert ex["sites"]==[51,4] and ex["digits"]==[[2,1],[9,7]]
    px,py = np.array(ex["masses"])
    assert px[2,0]>px[2,1] and py[2,0]>py[2,1]
    assert px[3,0]>px[3,1] and py[3,0]<py[3,1]
    assert px[4,0]<px[4,1] and py[4,0]>py[4,1]
    assert not r["prior"][i]
    assert r["outcome"][i][8:10]==[[1,1,1],[0,0,0]]
    assert all(v["direction"][i][2]==-1 for k in ("joint","add","mixture") for v in r["moves"][k])


def test_pooled_statistics():
    draws = np.random.default_rng(42).integers(0,WAVES,(201,WAVES))
    changes = np.zeros((3,WAVES,SIZE),int)
    changes[:,:,0] = 1
    changes[0,:,1] = -1
    est = estimate(changes.reshape(3,N),draws)
    assert np.allclose(est["ci"],200/(3*SIZE))
    assert est["wins"]==[WAVES]*3 and not est["positive"]
    changes = np.zeros_like(changes)
    changes[:,0,:] = 1
    draws = np.tile(np.arange(WAVES)[:,None],(1,WAVES))
    draws[1:12] = 0
    assert estimate(changes.reshape(3,N),draws)["ci"]==[0,100]


def test_live_replay():
    report = read(FILES/"report.json")
    rows = [r for p in parts() for r in p["waves"]]
    assert len(rows)==WAVES
    for r in rows:
        validate(r)
        # Disjoint inputs to the two actions at the second fork are impossible.
        # The same action must also give the same immediate saved result per row.
        item = r["policies"]
        for col in ("after","post","release"):
            known = {}
            for key,policy in item.items():
                if key=="single":
                    continue
                for j,act in enumerate(policy["action"]):
                    assert known.setdefault((j,act),policy[col][j])==policy[col][j]
    policies = report["policies"]
    for k in ("single","repeat","current","mixture","first","parent","local_parent",
              "products","left","right","split","opposite","add","capped"):
        for i,s in enumerate(SEEDS):
            def col(arm,metric):
                return np.array([q["policies"][arm][metric] for q in rows])
            name = k if k in rows[0]["policies"] else f"{k}-{s}"
            e = col(name,"correct")
            a = col(f"add-{s}","correct")
            data = policies[k]
            assert e.sum()==data["exact"][0 if name==k else i]
            assert (a>e).sum()==data["add_minus"]["wins"][i]
            assert (a<e).sum()==data["add_minus"]["losses"][i]
            assert np.all(col(name,"work").reshape(-1,WIDTH).sum(1)<=1024)
            assert np.isclose(100*(a.mean()-e.mean()),data["add_minus"]["seed_pp"][i])
    d = report["split"]
    assert np.array_equal(np.sum([d[k] for k in ("immediate","later","spill")],axis=0),
                          policies["repeat"]["add_minus"]["net"])


def test_simple_comparator_and_paired_examples():
    waves = [r for p in parts() for r in p["waves"]]
    report = read(FILES/"report.json")
    assert report["exploratory"]["current_crossed"]==0
    assert all(not np.any(np.asarray(r["policies"]["current"]["action"])%2) for r in waves)
    for i,aligned,correct in ((1582,14,1),(1588,12,0)):
        wave = waves[i//SIZE]
        j = i%SIZE
        pos = wave["fork"].index(j)
        data = wave["policies"]
        assert data["current"]["action"][pos]==aligned
        assert data["current"]["correct"][j]==correct
        assert data["repeat"]["correct"][j]==data["single"]["correct"][j]==0
        for s in SEEDS:
            assert data[f"add-{s}"]["action"][pos]==aligned+1
            assert data[f"add-{s}"]["correct"][j]==1-correct
            assert data[f"opposite-{s}"]["correct"][j]==correct
            if correct==0:
                assert data[f"first-{s}"]["correct"][j]==1
