from experiments.adaptive_clues.feasibility import plan


def test_repeatable_two_query_gap_and_controls():
    # Ask column 0 first, then column 1 if the reply is 0 or column 2 if it is 1.
    worlds = [(0,0,0),(0,1,0),(1,0,0),(1,0,1)]
    result = plan(worlds,[0,1,2])
    assert result["fixed"] == 3 and result["adaptive"] == result["greedy"] == 4
    assert result["crossings_hurt"] == result["crossings"] == 2


def test_independent_binary_choices_need_no_adaptation():
    result = plan([(0,0),(0,1),(1,0),(1,1)],[0,1])
    assert result["fixed"] == result["adaptive"] == result["greedy"] == 4
    assert result["crossings_hurt"] == 0
