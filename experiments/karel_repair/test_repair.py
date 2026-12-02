import numpy as np

from experiments.adaptive_karel.proposals import encoded
from experiments.karel_repair.search import Program, complemented, mask_permutation, prepare, replace, select_program, statements, topology


def parent(ast, mask):
    code = encoded(ast)
    return Program(ast,code,statements(ast),mask,(-sum(mask),0,len(statements(ast)),code),[])


def test_frontier_deduplicates_and_retains_shared_provenance():
    a={"run":[{"type":"move"},{"type":"turnRight"}]}
    b={"run":[{"type":"move"},{"type":"turnLeft"},{"type":"putMarker"}]}
    c={"run":[{"type":"turnLeft"}]}
    inputs=[parent(a,(True,False)),parent(b,(False,True)),parent(c,(False,True))]
    edits,fragments,number=prepare(inputs,set(), "test")
    assert len(edits)==number==len({p.code for p in edits})
    left=encoded({"type":"turnLeft"})
    assert fragments[left].occurrences==[(1,("run",1)),(2,("run",0))]
    child=replace(a,("run",1),fragments[left].ast)
    row=next(e for e in edits if e.code==encoded(child))
    assert (0,("run",1),left) in row.contexts
    assert topology(child)==topology(a)
    assert a["run"][1]["type"]=="turnRight"


def test_margin_preserving_placebo_and_complementarity():
    masks=np.array([[1,0,1],[0,1,0],[1,1,0],[0,0,1]],dtype=bool)
    placebo=mask_permutation(masks,np.random.default_rng(877))
    np.testing.assert_array_equal(masks.sum(0),placebo.sum(0))
    np.testing.assert_array_equal(masks.sum(1),placebo.sum(1))
    assert complemented(masks[0],masks[1])
    assert not complemented(masks[0],np.ones(3,dtype=bool))


def test_replay_counts_only_executed_candidates():
    root=parent({"run":[{"type":"move"}]},(False,False))
    cache=[((-1,6,1,"x"),100,23),((-2,0,1,"y"),401,32)]
    assert select_program(root,cache,[0,1],600,100)==(0,200,23,1)
    assert select_program(root,cache,[0,1],601,100)==(1,601,55,2)


def test_trace_placebo_changes_the_alignment_without_changing_entry_context():
    from types import SimpleNamespace

    from experiments.karel_repair.runtime import Point
    from experiments.karel_repair.search import shuffled_deltas

    entry=SimpleNamespace(heroRow=0,heroCol=0,heroDir="east",markers=np.zeros((1,1)))
    source=[Point(entry,np.array([x])) for x in (1.,2.,3.,4.,5.)]
    recipient=np.asarray([0,0,1,1,1],dtype=bool)
    donor=np.asarray([1,1,0,0,1],dtype=bool)
    swapped=shuffled_deltas(source,recipient,donor,np.random.default_rng(61))
    assert [p.delta.item() for p in swapped]==[2.,1.,4.,3.,5.]
    assert all(a.entry is b.entry for a,b in zip(source,swapped,strict=True))
    np.testing.assert_array_equal([p.delta.item() for p in source],[1.,2.,3.,4.,5.])


def test_gate_separates_the_cost_controls_from_the_trace_intervention():
    from experiments.karel_repair.audit import ARMS, summarize

    rows = []
    for i in range(256):
        limit = {arm:16 for arm in ARMS} | {"aligned":32,"trace_placebo":26}
        rows.append(dict(family=str(i),replay=True,extra_probes=3,eligible=i<24,strict_donor=i<6,
                         frontier=512,changed_edit_scores=0,chosen_trace_rank_changed=False,oracle_robust=i<34,
                         arms={arm:dict(archive=i<limit[arm],robust=i<limit[arm]) for arm in ARMS}))
    summary = summarize(rows)
    assert summary["best_rival"]=="raw"
    assert summary["gate"]
    assert 0 < summary["contrasts"]["trace_placebo"]["mean"] < .05
