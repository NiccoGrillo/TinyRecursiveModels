import pytest

from . import c6
from .build import ROOT


def test_c6_inclusion_and_identity():
    ledger=c6.read(ROOT)
    assert "experiments/cooperative/c6_model.py" in c6.validate(ledger, ROOT)
    miner=ledger["jobs"][0]
    row=miner.get("done") or miner["progress"]
    row["misses"]=row["rows"]+1
    with pytest.raises(AssertionError):
        c6.validate(ledger, ROOT)


def test_c6_preflight_does_not_count_as_training():
    ledger=c6.read(ROOT)
    probe=next(j for j in ledger["jobs"] if j["arm"]=="check")
    assert probe["done"]["optimizer_steps"]==0
    probe["done"]["checks"]["full"]["checks"]["closed"]=False
    with pytest.raises(AssertionError):
        c6.validate(ledger, ROOT)


def test_c6_live_replay_has_all_ten_methods_and_no_updates():
    ledger=c6.read(ROOT)
    trial=next(j for j in ledger["jobs"] if j["version"]=="p2")
    assert trial["done"]["optimizer_steps"]==0 and trial["done"]["trained"] is False
    trial["done"]["methods"].remove("release")
    with pytest.raises(AssertionError):
        c6.validate(ledger, ROOT)
