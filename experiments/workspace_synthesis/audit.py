"""Execution-path sensitivity check using the frozen Isambard replay."""
import json
import numpy as np
from experiments.decision_stability.model import sha256
from .analyze import unpack,HERE, ROOT, SEEDS, bootstrap, metric
from .model import ARMS


def main():
    job = json.loads((ROOT/"cluster.json").read_text())
    path = ROOT/"replay.json.gz"
    replay = unpack("replay.json",job)
    assert replay["protocol"]==sha256(HERE/"REPLAY.md") and replay["source"]==sha256(HERE/"replay.py")
    old = {a:unpack(a+"/result.json",job) for a in ARMS}
    original = old["bound"]
    index = original["index"]
    clock = json.loads((ROOT/"clock.json").read_text())
    assert sha256(HERE/"clock.py")==clock["source"]
    for arm in ARMS:
        for s in SEEDS:
            fit = json.loads((ROOT/arm/f"seed-{s}.json").read_text())
            assert replay["weights"][f"{arm}-{s}"]==fit["checkpoint"]
    assert replay["weights"]["bound-17"]==clock["weights"]
    active = np.array(index["active"])
    ids = np.array(index["ids"])
    logged = replay["rows"]
    assert len(logged)==active.sum()
    def fill(a):
        result = np.repeat(np.array(index["six"])[:,None],3,1)
        result[active] = np.array(a)
        return result
    common = ("serial","parent","confidence","equal","available8","independent_oracle")
    scores = {k:fill([[r[k]] for r in logged]) for k in common}
    for arm in (*ARMS,"zero","cross","left","right"):
        scores[arm] = fill([[r[f"{arm}-{s}"] for s in SEEDS] for r in logged])
    cached = {k:fill(np.array(v)[:,None]) for k,v in original["controls"].items() if not k.startswith("any")}
    for arm in (*ARMS,"zero","cross","left","right"):
        r = old[arm]["results"] if arm in ARMS else original["results"]
        mode = "aligned" if arm in ARMS else arm
        cached[arm] = fill(np.stack([np.array(r[str(s)][mode]["rows"])[:,0] for s in SEEDS],axis=1))
    live = np.array(clock["counts"])
    def contrast(x,y):
        return dict(different_counts=(x!=y).sum(0).tolist(),
                    gains=((x==81)&(y!=81)).sum(0).tolist(),losses=((x!=81)&(y==81)).sum(0).tolist())
    exact = {k:v==81 for k,v in scores.items()}
    failed = ~exact["available8"][:,0]
    outside = ~exact["independent_oracle"] & ~exact["serial"]
    witnesses = outside & exact["bound"] & ~exact["left"] & ~exact["right"]
    strict = witnesses & ~exact["zero"] & ~exact["single"] & ~exact["cross"]
    weights = bootstrap(len(active))
    identical = (scores["parent"][:,None,0]==scores["zero"]).all()
    result = dict(source=sha256(__file__),replay=sha256(path),state_errors=replay["mismatches"],
                  repeated_cached_count_changes=replay["cached_count_changes"],
                  live_vs_cached=contrast(live,cached["bound"][:,0]),
                  replay_vs_live=contrast(scores["bound"][:,0],live),
                  live_matches_replay=bool((scores["bound"][:,0]==live).all()),zero_parent_agree=bool(identical),
                  zero_parent=contrast(scores["zero"],scores["parent"]),
                  paired_changes={k:contrast(scores[k],v) for k,v in cached.items()},
                  counts={k:v.sum(0).tolist() for k,v in exact.items()},
                  among_initial_failures={k:v[failed].sum(0).tolist() for k,v in exact.items()},
                  bound_minus={k:metric(exact["bound"],v,weights) for k,v in exact.items() if k!="bound"},
                  proposed_witnesses=[ids[row].tolist() for row in witnesses.T],
                  further_exclude_zero_single_cross=[ids[row].tolist() for row in strict.T])
    (ROOT/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for k in ("state_errors","repeated_cached_count_changes","live_vs_cached","replay_vs_live","zero_parent",
              "counts","among_initial_failures"):
        print(k,result[k])
    print("bound vs serial",result["bound_minus"]["serial"])


if __name__=="__main__":
    main()
