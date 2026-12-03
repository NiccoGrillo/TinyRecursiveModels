"""Two branch-exclusive clauses jointly enable a bounded downstream proof."""
from experiments.proof_by_cases.controlled import models, propagate


def audit():
    # Case x derives p (6), case not-x derives s (7); each uses a conjunction.
    clauses=((-1,2),(-1,3),(1,4),(1,5),(-2,-3,6),(-4,-5,7))
    twin=tuple(c for c in clauses if c!=(1,5))
    p_clause=(-1,6)
    s_clause=(1,7)
    yes,_,dead_yes=propagate(clauses,(1,),3)
    no,_,dead_no=propagate(clauses,(-1,),3)
    assert not (dead_yes or dead_no)
    assert 6 in yes and 7 not in yes and 7 in no and 6 not in no
    assert not yes&no
    original=models(clauses)
    assert any(1 in m and -7 in m for m in original)
    assert any(-1 in m and -6 in m for m in original)
    assert all((1 not in m or 6 in m) and (-1 not in m or 7 in m) for m in original)
    target=(-6,-7)
    results={}
    for name,edges in (("none",()),("p_only",(p_clause,)),("s_only",(s_clause,)),
                       ("both",(p_clause,s_clause)),("order_placebo",(s_clause,p_clause))):
        _,trail,contradiction=propagate(clauses+edges,target,1)
        results[name]=dict(contradiction=contradiction,trail=trail)
    assert all(results[k]["contradiction"]==(k in ("both","order_placebo")) for k in results)
    assert not propagate(twin+(p_clause,),target,1)[2]
    witness=next(sorted(m) for m in models(twin) if -6 in m and -7 in m)
    return dict(results=results,satisfying_count=len(original),removed_premise_counterexample=witness)
