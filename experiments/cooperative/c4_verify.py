"""Offline replay of bounded diagnostic opportunities, using private C4 records.

Run after receipt verification. No solver, labels or training calls.
"""
from pathlib import Path
import hashlib
import json
import sys

import torch

from . import c4_panel


def opportunities(data):
    """Count action dependence, distinct from ability to choose a good action.

    Each entry holds the fixed result when four workers choose four particular
    actions. Off and fixed-self are the two options without donor retrieval.
    Extra coded private choices are a separate same-network intervention.
    """
    t = data["table"]
    if t.dtype!=torch.bool or t.ndim!=7 or t.shape[1:]!=(2,6,6,6,6,2):
        raise ValueError("two draws of the complete six-action panel table required")
    # Keep both noise draws aligned and retain identical worker and action order.
    y = t.flatten(2,5)
    no_peer = t[:,:,:2,:2,:2,:2].flatten(2,5)
    peers = t[:,:,2:,2:,2:,2:].flatten(2,5)
    def variable(x):
        return x.any(2) & ~x.all(2)
    all_hit = y.any(2)
    baseline = t[:,:,0,0,0,0]
    jointly = y.all(1).any(1)
    none = no_peer.all(1).any(1)
    result = {}
    for i,metric in enumerate(("returned","available")):
        result[metric] = dict(
            off_success=int(baseline[...,i].sum()),
            hindsight_success=int(all_hit[...,i].sum()),
            could_rescue=int((all_hit & ~baseline)[...,i].sum()),
            could_harm=int((~y.all(2) & baseline)[...,i].sum()),
            no_joint_solution=int((~all_hit[...,i]).sum()),
            peer_slot_required=int((all_hit & ~no_peer.any(2))[...,i].sum()),
            peer_slots_diverge=int(variable(peers)[...,i].any(1).sum()),
            fixed_action_success_both=int(jointly[...,i].sum()),
            fixed_action_requires_peer_both=int((jointly & ~none)[...,i].sum()))
    status = data["worker"]
    # For worker changes compare individual lanes, before group selection.
    sensitive = status[:,:,:,2:].any(-1) & ~status[:,:,:,2:].all(-1)
    # Partition possible improvements over off. Existing solutions from other
    # workers can make a genuine worker gain redundant at the group level.
    individual_gain = status.any(-1) & ~status[...,0]
    individual_loss = ~status.all(-1) & status[...,0]
    covered = baseline[...,1]
    result.update(
        worker_could_gain=int(individual_gain.sum()),
        worker_could_lose=int(individual_loss.sum()),
        panels_with_worker_gain=int(individual_gain.any(-1).sum()),
        already_covered_panels_with_worker_gain=int((individual_gain.any(-1) & covered).sum()),
        newly_covered_panels=int((individual_gain.any(-1) & ~covered).sum()),
        off_reader_misses=int((covered & ~baseline[...,0]).sum()),
    )
    result.update(layouts=len(t),continued_panels=2*len(t),worker_draws=8*len(t),
                  worker_switches_among_peer_actions=int(sensitive.sum()),
                  distinct_switching_layouts=int(sensitive.any(-1).any(-1).sum()))
    return result


def joint_outcomes(data,action):
    """Recover every observed metric for the same actions under full evidence."""
    assert action.dtype==torch.long and (action>=0).all() and (action<6).all()
    n=len(action)
    ordinal = ((action[:,0]*6+action[:,1])*6+action[:,2])*6+action[:,3]
    chosen = data["table"].flatten(2,5)[torch.arange(n),:,ordinal]
    w=data["worker"].gather(-1,action[:,None,:,None].expand(n,2,4,1)).squeeze(-1)
    return torch.cat((chosen,w),-1)


def decompose(data,arm):
    """Restore histories at a control's actions, then change the policy.

    This is a path-specific, post-hoc calculation. We only have masked writes
    at the actions selected under the mask. No reverse decomposition is assumed.
    """
    control = data["result_"+arm]
    action = data["action_"+arm]
    restored = joint_outcomes(data,action)
    deployed = data["result_router"]
    inactive = (action<2)[:,None,:].expand(-1,2,-1)
    assert torch.equal(control[...,2:][inactive],restored[...,2:][inactive])
    def changes(new,old):
        return dict(gains=int((new & ~old).sum()),losses=int((~new & old).sum()))
    result = dict(donor_slot_decisions=int((action>=2).sum()),
                  changed_decisions=int((action!=data["action_router"]).sum()))
    for key,idx in (("returned",0),("available",1),("worker",slice(2,None))):
        x,y,z = [r[...,idx] for r in (control,restored,deployed)]
        result[key] = dict(control=int(x.sum()),restored=int(y.sum()),deployed=int(z.sum()),
                           restore_evidence=changes(y,x),change_actions=changes(z,y))
    return result


def verify(data,name,summary):
    n = {"failed":280,"mixed":280,"natural":256}[name]
    ids = data["ids"]
    assert ids.shape==(n,) and ids.unique().numel()==n and 0<=ids.min() and ids.max()<8192
    protected = data["protected"]
    if name=="failed":
        assert not protected.any()
    if name=="mixed":
        assert protected.any(-1).all() and not protected.all(-1).any()
    if name=="natural":
        assert torch.equal(ids,torch.arange(256))
    t,w = data["table"],data["worker"]
    base = protected.any(-1)[:,None]
    assert (t[...,0]<=t[...,1]).all()
    # Independently derive coverage of all 1,296 joint choices from worker flags.
    expected = base.reshape(n,1,1,1,1,1)
    for i in range(4):
        shape = [n,2,1,1,1,1]
        shape[i+2]=6
        expected = expected | w[:,:,i].reshape(shape)
    assert torch.equal(t[...,1],expected)
    for arm in ("router","scrambled","uniform","off","self"):
        assert torch.equal(joint_outcomes(data,data["action_"+arm]),data["result_"+arm])
    expected = c4_panel.describe(data)
    for key in ("actions","methods","opportunity"):
        assert expected[key]==summary[key]
    for arm,contrasts in expected["contrasts"].items():
        for metric in ("returned","available","worker"):
            for key in ("gains","losses","by_draw","net"):
                assert contrasts[metric][key]==summary["contrasts"][arm][metric][key]
    out = opportunities(data)
    out["decomposition"] = {k:decompose(data,k) for k in ("private","single","endpoint")}
    assert out["newly_covered_panels"] == out["available"]["could_rescue"]
    for i,metric in enumerate(("returned","available")):
        row=out[metric]
        assert row["hindsight_success"]==summary["replay"]["oracle_success"][i]
        assert row["off_success"]==summary["methods"]["off"][metric]["hits"]
        assert row["could_rescue"]+row["could_harm"]==sum(
            summary["replay"][k][i] for k in ("varied_layouts","varied_both"))
    return out


def report(folder,job):
    record = job["done"]
    assert record["job"]==job["id"] and job["state"]=="COMPLETED"
    rows = {}
    seen = set()
    for name in ("failed","mixed","natural"):
        src = folder/(name+".pt")
        assert hashlib.sha256(src.read_bytes()).hexdigest()==record["stages"][name]["sha256"]
        data = torch.load(src,map_location="cpu",weights_only=True)
        if name!="natural":
            assert not seen.intersection(data["ids"].tolist())
            seen.update(data["ids"].tolist())
        rows[name] = verify(data,name,record["screen"][name])
    return dict(job=job["id"],verified=True,panels=rows)


if __name__=="__main__":
    ledger = json.loads((Path(__file__).parent/"evidence/c4.json").read_text())
    print(json.dumps(report(Path(sys.argv[1]),ledger["jobs"][-1]),indent=2))
