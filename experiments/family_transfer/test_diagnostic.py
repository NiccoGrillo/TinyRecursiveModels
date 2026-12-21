"""Synthetic flag tests for the separate, post hoc FPRM summary."""
import numpy as np
import pytest

from . import diagnostic as d


def fixture():
    n = 2*d.BATCH
    flags = np.zeros((n,2,d.LANES),dtype=bool)
    return dict(strict=flags.copy(),shortest=flags.copy(),exact=flags.copy(),
                first=np.broadcast_to(np.arange(d.LANES,dtype=np.int16),flags.shape).copy(),
                steps=np.broadcast_to(np.array(d.CLOCKS,np.int16),(n,2)).copy(),
                halted=np.zeros((n,2),dtype=bool),
                choice=np.zeros((n,2,len(d.METHODS),len(d.SEEDS)),dtype=np.uint8))


def test_orientation_and_failure_partition():
    f = fixture()
    f["strict"][0,0,:4] = True
    f["strict"][1,0,4:6] = True
    f["strict"][2,0,1:3] = True
    f["shortest"][:] = f["strict"]
    f["exact"][[0,1,2],0,[0,4,1]] = True
    f["first"][2,0,3:] = 3
    f["choice"][0,0,d.READER] = [1,0,4,0]
    f["choice"][1,0,d.READER] = 4
    f["choice"][2,0,d.READER] = 3
    f["choice"][2,0,d.METHODS.index("consensus")] = 1
    result = d.summarize(f)["by_clock"]["100"]
    v = result["per_view"]
    assert v["exact"]["correct"] == [1,1,0,0,1,0,0,0]
    assert v["exact"]["identity_or_flip"] == 2 and v["exact"]["additional_from_other_six"] == 1
    assert v["strict"]["gains_over_identity"][1] == 1
    assert v["strict"]["losses_to_identity"][4] == 1
    assert v["exact_picks_pooled"] == [2,0,0,0,4,0,0,0]
    identity = result["identity_strata"]
    assert identity["exact"]["returned_other_shortest"] == [1,0,0,0]
    assert identity["strict"]["failed"] == [0,0,1,0]
    assert identity["not_strict"]["returned_strict"] == [1,1,1,1]
    failure = result["strict_failures"]
    assert failure["no_solution_in_bank"] == 2*d.BATCH-3
    assert failure["missed_by_fit"] == [1,1,2,1]
    assert failure["layouts_with_any_miss"] == 2
    assert failure["mistaken_decisions_by_number_of_copies"] == [0,1,0,0,0,4,0,0,0]
    assert failure["missed_layouts_by_number_of_failing_fits"] == [0,1,0,0,1]
    assert failure["consensus_correct_on_missed_layouts"] == 2
    assert failure["reference_available_on_missed_layouts"] == 2


def test_cross_horizon_signs_and_fit_pairing():
    f = fixture()
    f["strict"][0,0,1] = True
    f["strict"][0,1,1] = True
    f["strict"][1,0,1] = True
    f["shortest"][:] = f["strict"]
    f["choice"][0,0,d.READER] = [1,0,1,0]
    f["choice"][0,1,d.READER] = [0,1,1,0]
    f["choice"][1,0,d.READER] = 1
    f["choice"][0,1,d.METHODS.index("q")] = 1
    result = d.summarize(f)["reader100_minus_400"]
    x = result["strict"]["no_energy"]
    assert x["change_pp"] == 100/(2*d.BATCH)
    assert x["gains"] == [2,1,1,1] and x["losses"] == [0,1,0,0]
    assert x["layouts_with_both_signs"] == 1 and x["discordant_layouts"] == 2
    assert result["strict"]["q"]["losses"] == [0,1,0,1]
    assert result["exact"]["no_energy"]["low_pp"] is None
    assert result["exact"]["no_energy"]["change_pp"] == 0
    assert "criterion" not in x


def test_invalid_duplicate_is_rejected():
    f = fixture()
    f["first"][1,0,4] = 0
    f["choice"][1,0,d.READER] = 4
    with pytest.raises(ValueError,match="first duplicate"):
        d.summarize(f)
