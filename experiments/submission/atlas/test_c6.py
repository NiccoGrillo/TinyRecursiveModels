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


def test_c6_development_comparison_is_paired_and_bound_to_seals():
    from experiments.cooperative.c6_development import paired
    ledger=c6.read(ROOT)
    trial=ledger["results"]
    assert trial["decision"]["exploratory"] and not trial["decision"]["development_screen_passed"]
    assert paired(26,18,272,65536)==trial["contrasts"]["release"]["conditional_worker"]
    assert paired(31,13,272,65536)==ledger["contrasts"]["arms"]["private"]["rescue"]
    trial["jobs"][0]["sealed_sha"]="0"*64
    with pytest.raises(AssertionError):
        c6.validate(ledger, ROOT)


def test_c6_reject_changed_rescue_count():
    ledger=c6.read(ROOT)
    ledger["results"]["methods"]["private"]["conditional_worker"]["hits"]+=1
    with pytest.raises(AssertionError):
        c6.validate(ledger, ROOT)
