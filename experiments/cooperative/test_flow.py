"""Synthetic-only tests for retrospective C3 flow counts and integrity."""
import json

import numpy as np
import pytest

from . import flow as f
from .test_score import campaign, reseal


@pytest.fixture(autouse=True)
def synthetic_receipts(monkeypatch):
    # Reuse the synthetic sealed campaign without touching any real job records.
    monkeypatch.setattr(f.s,"cache",lambda seed: ([str(seed),"a"*64],{"solver":[str(seed),"b"*64]}))
    monkeypatch.setattr(f.s,"training_code",lambda path: {"controller.py":"c"*64})


def test_effective_support_matches_brute_force():
    a = np.arange(256)[:,None] & (1 << np.arange(8))
    hit = a > 0
    expected = np.stack([~np.delete(hit,j,axis=1).any(1) for j in range(4,8)],axis=1)
    assert np.array_equal(f.effective(hit),expected)
    assert expected.sum() == 8  # per worker, all fail or only that worker succeeds


def test_post_cast_statistics_and_empty_denominators():
    support = np.zeros((2,2,4),np.uint8)
    rms = np.zeros_like(support,dtype=np.float32)
    support[0,0,1] = 9
    rms[0,0,1] = .125
    stats = f.writes(support,rms)
    first, second = stats["step_6"], stats["step_24"]
    assert first["active"] == {"count":1,"n":8,"fraction":.125}
    assert first["cells"]["mean"] == 9/8
    assert first["rms"]["mean"] == .125/8
    assert first["rms_over_changed_cells"]["mean"] == pytest.approx(1.25)
    assert second["rms_over_changed_cells"]["mean"] is None
    assert f.writes(support[:0],rms[:0])["step_6"]["active"]["fraction"] is None


def test_matched_grids_and_returned_answer_are_different_questions():
    grid = np.zeros((2,len(f.s.METHODS),8,900),np.uint8)
    choice = np.zeros(grid.shape[:2],np.uint8)
    linked,off,marginal,swap = f.COLS
    # Native is all zero. Both matched answers differ from native, but only
    # one position differs between the two recipients.
    grid[0,linked,4,:10] = 2
    grid[0,off,4,:9] = 2
    choice[0,[linked,off]] = 4
    # Selecting a different index need not change the returned grid.
    grid[1,linked,4,0] = grid[1,marginal,5,0] = 3
    choice[1,linked],choice[1,marginal] = 4,5
    grid[1,swap,4,0] = 3
    workers,answers = f.distances(grid,choice)
    assert workers[0,0,0] == 1 and answers[0,0] == 1
    assert workers[1,1].tolist() == [1,1,0,0] and answers[1,1] == 0
    assert not workers[1,2].any() and answers[1,2] == 1


def test_help_harm_and_cancellation():
    # Each possible replay-to-linked panel transition appears once.
    before, after = np.repeat(np.arange(3),3), np.tile(np.arange(3),3)
    states = np.stack([after,before],1)
    hit = np.zeros((9,2,8),bool)
    hit[:,:,4] = states > 0
    hit[2,0,5] = True  # two available rescues on one layout
    hit[8,1,4],hit[8,1,5] = False,True  # gained and lost one, unchanged coverage
    workers = (hit[:,0,4:] != hit[:,1,4:]).astype(int)
    answer_changes = (after != before).astype(int)
    r = f.contrast(hit, states == 2,1,workers,answer_changes)
    assert r["panel_transitions"] == np.ones((3,3),int).tolist()
    assert r["recipient"]["net"] == 1
    assert r["availability"]["net"] == r["returned"]["net"] == 0
    assert r["returned"]["gains"] == r["returned"]["losses"] == 2
    assert r["panels_with_both"]["count"] == 1
    assert r["gained_availability_and_returned"] == r["lost_availability_and_correct_return"] == 1
    assert r["regained_selection_given_both_available"] == r["lost_selection_given_both_available"] == 1
    rep = r["single_replacement"]
    assert rep["other_seven_failed"] == dict(count=18,n=36,fraction=.5)
    assert rep["availability"]["replay"] == 24 and rep["availability"]["gains"] == 3
    assert rep["conditional"]["n"] == 18
    with pytest.raises(ValueError,match="unchanged grid"):
        f.contrast(hit,states == 2,1,np.zeros_like(workers),answer_changes)


def test_sealed_replay_and_stratification(campaign):
    root,sha,runs = campaign
    stage = root/"synthetic.sha256"
    stage.write_text("synthetic")
    for path,_ in runs:
        with np.load(path/"predictions.npz",allow_pickle=False) as archive:
            p = dict(archive)
        p["support"][:,f.COLS[0],0,0] = 36
        p["rms"][:,f.COLS[0],0,0] = .25
        np.savez_compressed(path/"predictions.npz",**p)
    runs = [(path,reseal(path)) for path,_ in runs]
    report = f.analyze(root,sha,runs[::-1],stage,root)
    serial = json.dumps(report,allow_nan=False)
    assert report["exploratory"] and "primary_pass" not in serial and str(root) not in serial
    all_panels = report["strata"]["all"]["overall"]
    failures = report["strata"]["protected_four_failed_strict"]
    assert all_panels["panels"] == 64 and all_panels["distinct_layouts"] == 32
    assert failures["overall"]["panels"] == 56 and failures["by_fit"]["17"]["panels"] == 28
    assert failures["overall"]["methods"]["off"]["other_seven_failed"]["strict"]["fraction"] == 1.
    assert all_panels["methods"]["linked"]["writes"]["step_6"]["active"]["fraction"] == .25
    assert all_panels["methods"]["linked"]["other_seven_failed"]["strict"]["count"] == 104
    for rival in f.RIVALS:
        row = all_panels["comparisons"]["linked-"+rival]
        assert row["recipient_grids"]["changed"]["count"] == 40
        assert row["returned_grids"]["changed"]["count"] == 40
        assert row["strict"]["returned"]["net"] == row["strict"]["availability"]["net"] == 40
        assert row["exact"]["returned"]["net"] == 32
        assert row["different_write_summaries"]["step_6"]["count"] == 64


def test_blinded_failure_before_label_access(campaign,monkeypatch):
    root,sha,runs = campaign
    monkeypatch.setattr(f.s,"labels",lambda *_:pytest.fail("opened labels"))
    with pytest.raises(ValueError,match="coverage"):
        f.analyze(root,sha,runs[:-1])
    (runs[-1][0]/"predictions.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="hash"):
        f.analyze(root,sha,runs)
