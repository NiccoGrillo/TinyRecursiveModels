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
