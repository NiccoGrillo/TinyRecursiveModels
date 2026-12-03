from experiments.conditional_memory.controlled import audit


def test_distinct_conditional_results_both_matter_at_fixed_budget():
    result=audit()
    assert result["results"]["both"]["contradiction"]
    assert not result["results"]["p_only"]["contradiction"]
    assert not result["results"]["s_only"]["contradiction"]
    assert result["results"]["both"]==result["results"]["order_placebo"]
    assert -6 in result["removed_premise_counterexample"] and -7 in result["removed_premise_counterexample"]
