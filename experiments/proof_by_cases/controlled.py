"""Bounded proof by cases with an exhaustive certificate and a paired premise change."""
from itertools import product

# Anonymous Boolean variables are x, a, b, c, d, q, r in that order.
BASE = ((-1,2),(-1,3),(1,4),(1,5),(-2,-3,6),(-4,-5,6),(-6,7))
TWIN = tuple(clause for clause in BASE if clause!=(1,5))


def propagate(clauses, forced=(), steps=100):
    assigned = set(forced)
    trace = []
    while True:
        units = []
        for clause in clauses:
            if any(lit in assigned for lit in clause):
                continue
            remaining = [lit for lit in clause if -lit not in assigned]
            if not remaining:
                return assigned,trace,True
            if len(remaining)==1:
                units.extend(remaining)
        if len(trace)==steps or not units:
            return assigned,trace,False
        chosen = min(units,key=lambda lit:(abs(lit),lit))
        assigned.add(chosen)
        trace.append(chosen)


def models(clauses):
    return [{i if bit else -i for i,bit in enumerate(bits,start=1)}
            for bits in product((False,True),repeat=7)
            if all(any((lit>0)==bits[abs(lit)-1] for lit in clause) for clause in clauses)]


def verify(clauses):
    a,at,dead_a = propagate(clauses,(-1,),3)
    b,bt,dead_b = propagate(clauses,(1,),3)
    common = a & b
    fresh,fresh_trace,parent_dead = propagate(clauses,common,1)
    continued_a,_,_ = propagate(clauses,a,1)
    continued_b,_,_ = propagate(clauses,b,1)
    flat,_,flat_dead = propagate(clauses,(),7)
    _,_,direct_dead = propagate(clauses,(-7,),7)
    solutions = models(clauses)
    assert all(any(v in model for model in solutions) for v in (1,-1))
    assert not (flat_dead or dead_a or dead_b or parent_dead)
    assert all(fresh<=model for model in solutions)
    assert all(a<=model for model in solutions if -1 in model)
    assert all(b<=model for model in solutions if 1 in model)
    return dict(branch_a=at,branch_b=bt,common=sorted(common),continuation=fresh_trace,
                exact_models=len(solutions),unforced_case=any(-7 in m for m in solutions),
                countermodel=next((sorted(m) for m in solutions if -7 in m),None),
                unbranched_proves=7 in flat, shared_proves=7 in fresh,
                separate_proves=(7 in continued_a and 7 in b) or (7 in a and 7 in continued_b),
                direct_proves=direct_dead,branch_steps=[len(at),len(bt)],parent_steps=len(fresh_trace))


def audit():
    intact=verify(BASE)
    crossed=verify(TWIN)
    placebo=verify(BASE[::-1])
    assert intact==placebo
    assert intact["shared_proves"] and not intact["separate_proves"] and not intact["direct_proves"]
    assert not crossed["shared_proves"] and crossed["unforced_case"]
    return dict(intact=intact,crossed=crossed,placebo=placebo)
