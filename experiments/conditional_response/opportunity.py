"""Post-result opportunity bounds on the locked ledger. No training or routing."""
import gzip
import json

import numpy as np

from experiments.decision_stability.model import sha256
from .trajectories import HERE


def audit(rows):
    exact = {k: np.array([r["count"][k] == 81 for r in rows]) for k in rows[0]["count"]}
    exact["stitch"] = np.array([r["stitch"] for r in rows])
    off = np.array([r["abstain"] for r in rows])
    ref, probe = exact["native13"], exact["probe"]
    gain, loss = probe & ~ref, ref & ~probe

    def union(*names):
        return np.logical_or.reduce([exact[k] for k in names])

    def subset(index):
        return dict(n=int(index.sum()), solved={k:int((v & index).sum()) for k,v in exact.items()})

    def witnesses(index):
        return [dict(id=r["id"], count=r["count"], pre_stitch=r["pre_stitch"],
                     stitch=r["stitch"], selected=r["selected"]) for i,r in enumerate(rows) if index[i]]

    def uniquely_solved(k):
        return int((exact[k] & ~union(*(name for name in exact if name != k))).sum())

    lane_any = union("first_lane", "second_lane")
    assert not (exact["selector"] & ~lane_any).any()
    assert not (lane_any & ~exact["stitch"]).any()
    assert not (off & (probe != exact["native12"])).any()
    choices = ("native13", "selector", "unsigned", "uncertainty", "history", "direct", "raw")
    bounds = {"native13_or_probe": ("native13", "probe"),
              "native13_or_selector": ("native13", "selector"),
              "native13_or_selector_or_probe": ("native13", "selector", "probe"),
              "simple_options": choices, "simple_options_plus_probe": (*choices, "probe")}
    return dict(parents=len(rows), additional_to_reach_two_points=int(np.ceil(.02*len(rows))),
                target_total=int(ref.sum()+np.ceil(.02*len(rows))),
                selector_missed_available=int((lane_any & ~exact["selector"]).sum()),
                only_stitch=int((exact["stitch"] & ~lane_any).sum()),
                union_bounds={k:dict(options=v, solved=int(union(*v).sum())) for k,v in bounds.items()},
                unique_across_all_recorded={k:uniquely_solved(k) for k in exact},
                subsets=dict(bypassed=subset(off), active=subset(~off),
                             neither_shadow_exact=subset(~union("shadow_a", "shadow_b")),
                             neither_native13_nor_selector=subset(~(ref | lane_any)),
                             neither_native16_nor_native13_nor_selector=subset(~(ref | lane_any | exact["native16"]))),
                gains=witnesses(gain), losses=witnesses(loss),
                wrong_cells_native13_on_misses=np.percentile(
                    [81-r["count"]["native13"] for r in rows if r["count"]["native13"]<81], [0,25,50,75,100]).tolist())


def main():
    archive = HERE/"evaluation.json.gz"
    assert sha256(archive) == json.loads((HERE/"report.json").read_text())["archive"]
    rows = json.loads(gzip.decompress(archive.read_bytes()))["rows"]
    result = audit(rows)
    result.update(source=sha256(__file__), archive=sha256(archive),
                  status="Exploratory hindsight bounds. They require labels and ignore extra execution cost.")
    (HERE/"opportunity.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print({k:v["solved"] for k,v in result["union_bounds"].items()})
    print(result["unique_across_all_recorded"])


if __name__ == "__main__":
    main()
