import pytest

from experiments.adaptive_karel.planner import crossed_replies, evaluate, plan


def test_adaptive_advantage_and_crossed_replies():
    rows = [(0,0,0,0),(0,1,0,1),(1,0,0,2),(1,0,1,3)]
    rules = plan(rows)
    assert rules["fixed"][0]==3
    assert rules["adaptive"]==(4,0,{0:1,1:2,None:1})
    assert crossed_replies(rows,rules["adaptive"])==dict(distinct_followups=2,crossed=2,harmed=2)
    for rule in rules.values():
        assert sum(evaluate(rows,rule,actual)["exact"] for actual in rows)==rule[0]


def test_final_grid_modes_and_unmatched_replies():
    rows = [(0,0,0),(1,0,0),(1,1,1)]
    rules = plan(rows)
    for rule in rules.values():
        assert evaluate(rows,rule,(2,2,0))["exact"]
        assert evaluate(rows,rule,(2,2,0))["matched_queries"]==0
    assert rules["fixed"][0]==rules["adaptive"][0]==3
    assert plan([(0,0,0,5),(0,0,0,6)])["adaptive"][0]==1


def test_empty_candidate_set_is_not_a_policy():
    with pytest.raises(ValueError):
        plan([])


def test_unmatched_first_reply_keeps_second_query():
    rows = [(0,0,0),(0,0,0),(1,1,1)]
    for rule in plan(rows).values():
        result = evaluate(rows,rule,(2,1,1))
        assert result["second"]==1 and result["exact"] and result["matched_queries"]==1
