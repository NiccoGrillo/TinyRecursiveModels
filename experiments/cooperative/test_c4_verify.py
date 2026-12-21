import torch
from .c4_verify import decompose, joint_outcomes, opportunities


def test_repeated_vs_noise_specific():
    t = torch.zeros((3,2,6,6,6,6,2),dtype=torch.bool)
    t[0,:,1] = True
    t[1,:,2] = True
    t[2,0,3] = True
    t[2,1,4] = True
    w = torch.zeros((3,2,4,6),dtype=torch.bool)
    w[1,0,1,5]=True
    result = opportunities(dict(table=t,worker=w))
    for k in ("returned","available"):
        r=result[k]
        assert r["off_success"]==0 and r["could_rescue"]==6
        assert r["peer_slot_required"]==4 and r["peer_slots_diverge"]==2
        assert r["fixed_action_success_both"]==2 and r["fixed_action_requires_peer_both"]==1
    assert result["worker_switches_among_peer_actions"]==result["distinct_switching_layouts"]==1
    assert result["worker_could_gain"]==result["panels_with_worker_gain"]==1
    assert result["newly_covered_panels"]==1 and result["already_covered_panels_with_worker_gain"]==0
    t[2,0,...,1] = True  # already covered by a protected grid
    w[2,0,1,1]=True
    result = opportunities(dict(table=t,worker=w))
    assert result["newly_covered_panels"]==1 and result["panels_with_worker_gain"]==2
    assert result["already_covered_panels_with_worker_gain"]==1


def test_restore_histories_before_changing_decision():
    t = torch.zeros((1,2,6,6,6,6,2),dtype=torch.bool)
    t[0,0,2] = True
    w = torch.zeros((1,2,4,6),dtype=torch.bool)
    w[0,0,0,2] = True
    a = torch.tensor([[2,0,0,0]])
    b = torch.tensor([[3,0,0,0]])
    data = dict(table=t,worker=w,action_private=a,action_router=b,
                result_private=torch.zeros((1,2,6),dtype=torch.bool))
    data["result_router"] = joint_outcomes(data,b)
    d = decompose(data,"private")
    assert d["changed_decisions"]==1 and d["donor_slot_decisions"]==1
    for key in ("worker","available","returned"):
        assert d[key]["restore_evidence"]==dict(gains=1,losses=0)
        assert d[key]["change_actions"]==dict(gains=0,losses=1)
