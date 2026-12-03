from experiments.proof_by_cases.controlled import BASE, TWIN, audit, models, propagate


def test_shared_write_changes_continuation_with_satisfiable_opposite_cases():
    result = audit()
    assert result["intact"]["common"] == [6]
    assert result["intact"]["continuation"] == [7]
    assert result["intact"]["shared_proves"] and not result["intact"]["direct_proves"]
    assert not result["intact"]["separate_proves"]
    assert not result["intact"]["unbranched_proves"]
    assert result["placebo"] == result["intact"]
    assert -7 in result["crossed"]["countermodel"]


def test_capped_independent_cases_still_require_two_continuations():
    for x in (-1,1):
        partial,trace,contradiction = propagate(BASE,(x,),3)
        assert len(trace)==3 and not contradiction
        assert 6 in partial and 7 not in partial
        continued,spent,contradiction = propagate(BASE,partial,1)
        assert spent == [7] and 7 in continued and not contradiction
    assert any(-7 in m and -1 in m for m in models(TWIN))
