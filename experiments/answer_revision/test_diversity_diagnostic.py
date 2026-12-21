"""Synthetic CPU fixtures for endpoint and ablation diagnostics."""
import json

import numpy as np
import pytest

from . import diversity_diagnostic as d
from . import report as r
from . import test_report as fixture


def panel():
    a = fixture.record()
    # Row 0 has one unique endpoint among eight. Row 1 has one among
    # the first four, then four new ones. Unavailable donor edits repeat A.
    for i, width in ((0, 8), (1, 4)):
        a["first"][i, :, :width] = 0
        for site in ("site_paired", "site_all_peers"):
            j = r.INDEX[site]
            a["first"][i, j, 8:] = 0
            a["edits"][i, j] = 0
            a["borrowed"][i, j] = 0
    fixture.set_hit(a, 0, "width12", 11)
    j = r.INDEX["private"]
    a["first"][1, j, 8:] = 8
    a["edits"][1, j] = 3
    a["absent"][1, j] = 3
    fixture.set_hit(a, 1, "private", 8)
    for i in (2, 3, 4, 5):
        fixture.set_hit(a, i, "paired", 8)
    fixture.set_hit(a, 3, "own", 8)
    fixture.set_hit(a, 4, "unlinked", 8)
    fixture.set_hit(a, 5, "private", 8)
    # A valid original is not an all-eight-failed case. One-site choice
    # displaces it with a shortest-path hit failing input preservation.
    for method in r.METHODS:
        fixture.set_hit(a, 6, method, 0)
    j = r.INDEX["site_private"]
    a["choice"][6, j] = 8
    a["scores"][6, j, 8] = 5.
    a["shortest"][6, j, 8] = True
    return a


def test_unanimity_and_exclusive_examples():
    a = panel()
    result = d.analyze([a, a])
    json.dumps(result, allow_nan=False)
    assert result["all_eight_failed"] == dict(panels=30, by_seed=[15, 15], distinct_layouts=15)
    unanimous = result["all_eight_identical"]
    assert unanimous["panels"] == 2 and unanimous["methods"]["width12"]["returned"]["panels"] == 2
    table = result["by_distinct_first_four"]
    assert [table[str(k)]["panels"] for k in (1, 2, 3, 4)] == [4, 0, 0, 26]
    assert table["1"]["methods"]["private"]["returned"]["panels"] == 2
    examples = result["examples"]
    assert examples["private"]["layout"] == 1 and examples["private"]["draft_first"] == [8]*4
    assert examples["private"]["valid_drafts"] == [True]*4
    assert examples["private"]["outside_first_four"] == [3]*4
    assert examples["paired"]["layout"] == 2 and examples["paired"]["methods_with_solution"] == ["paired"]
    site = result["private_site_control"]
    assert site["strict_losses"]["panels"] == site["still_pass_shortest"]["panels"] == 2


def test_ablations_count_returns_separately_from_availability():
    a = panel()
    b = panel()
    # One qualifying draft is available but hidden from the chosen answer.
    b["scores"][2, 0, 8] = 1.
    b["choice"][2, 0] = 0
    result = d.analyze([a, b])
    overlap = result["returned_overlap"]
    assert overlap["paired_not_private"]["panels"] == 5
    assert overlap["paired_not_private_also_own"]["panels"] == 2
    assert overlap["paired_not_private_or_own"]["panels"] == 3
    assert overlap["paired_not_private_or_own_also_unlinked"]["panels"] == 2
    assert overlap["paired_not_private_own_or_unlinked"]["by_seed"] == [1, 0]
    assert overlap["paired_only_available"]["panels"] == 2
    assert overlap["paired_only_available_and_returned"]["panels"] == 1
    group = result["by_distinct_first_four"]["4"]["methods"]["paired"]
    assert group["available"]["panels"] == 8 and group["returned"]["panels"] == 7


def test_no_example_and_changed_choice():
    a = fixture.record()
    assert d.analyze([a, a])["examples"] == {"paired": None, "private": None}
    with pytest.raises(ValueError, match="missing solver"):
        d.analyze([a])
    a["choice"][0, 0] = 1
    with pytest.raises(ValueError, match="selection mismatch"):
        d.analyze([a, a])


def test_reject_changed_registered_report(tmp_path, monkeypatch):
    file = tmp_path/"report.json"
    file.write_text("{}")
    with pytest.raises(ValueError, match="unexpected registered"):
        d.verified(tmp_path)
    monkeypatch.setattr(d, "REPORT_SHA", r.sha(file))
    monkeypatch.setattr(r, "report", lambda root: {"changed": True})
    with pytest.raises(ValueError, match="registered replay differs"):
        d.verified(tmp_path)


def test_published_replay_and_seal_binding(monkeypatch):
    result = d.report()
    assert result["exploratory"] and "primary_pass" not in result
    assert [e["layout"] for e in result["examples"].values()] == [2455, 16060]
    original = r.sha

    def changed(path):
        return "0"*64 if path.name == "decisions.npz" else original(path)

    monkeypatch.setattr(r, "sha", changed)
    with pytest.raises(ValueError, match="sealed artifact"):
        d.verified(r.EVIDENCE)
