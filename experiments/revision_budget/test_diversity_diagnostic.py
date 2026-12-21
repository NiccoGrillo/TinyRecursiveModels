"""CPU-only fixtures for the four fixed endpoint groups and sealed replay."""
import json

import pytest

from . import diversity_diagnostic as d
from . import report as r
from . import test_report as fixture


def panels(monkeypatch):
    monkeypatch.setattr(r, "N", 16)
    records = [fixture.record(seed) for seed in r.SEEDS]
    for a in records:
        # Row 0 has eight identical grids. Rows 1, 2 and 3 have 1, 2 and 3
        # different editable endpoints respectively, with different tails.
        a["first"][0, :, :8] = 0
        for row in (1, 2, 3):
            a["first"][row, :, row:4] = 0
        for method in r.DRAFTS:
            fixture.hit(a, 0, method, 8)
        fixture.hit(a, 0, "width12", 11)
        fixture.hit(a, 1, "private_8000", 8)
        fixture.hit(a, 2, "paired_16000", 8)
        fixture.hit(a, 3, "private_16000", 8, returned=False)
        # Exclude an original reader miss, which is not an all-failed panel.
        for method in r.METHODS:
            fixture.hit(a, 5, method, 2, returned=False)
    fixture.hit(records[0], 4, "private_16000", 8)
    return records


def test_endpoint_partition_and_budget_switches(monkeypatch):
    result = d.analyze(panels(monkeypatch))
    json.dumps(result, allow_nan=False)
    groups = result["by_distinct_first_four"]
    assert [groups[str(k)]["panels"] for k in range(1, 5)] == [4, 2, 2, 22]
    assert result["all_eight_failed"]["panels"] == 30
    assert result["all_eight_failed"]["net_longer_returns"] == 1
    assert groups["1"]["longer_minus_shorter"]["private"]["losses"]["panels"] == 2
    assert groups["2"]["longer_minus_shorter"]["paired"]["gains"]["panels"] == 2
    assert groups["4"]["longer_minus_shorter"]["private"]["gains"]["by_seed"] == [1, 0]
    assert groups["2"]["paired_minus_private"]["16000"]["net"] == 2
    assert groups["1"]["paired_minus_private"]["8000"]["net"] == -2
    method = groups["3"]["methods"]["private_16000"]
    assert method["available"]["panels"] == 2 and method["returned"]["panels"] == 0
    assert method["any_edit"]["panels"] == 2


def test_unanimity_is_nested_and_requires_same_panel(monkeypatch):
    records = panels(monkeypatch)
    row = d.analyze(records)["all_eight_identical"]
    assert row["panels"] == 2 and row["distinct_layouts"] == 1
    assert row["every_editor"]["panels"] == 2 and row["any_editor_but_not_width12"]["panels"] == 0
    # One solver's copy of this layout no longer has unanimous originals.
    records[0]["first"][0, :, 7] = 7
    row = d.analyze(records)["all_eight_identical"]
    assert row["every_editor"]["by_seed"] == [0, 1]
    assert row["methods"]["width12"]["returned"]["panels"] == 1


def test_invalid_or_incomplete_deployments(monkeypatch):
    records = panels(monkeypatch)
    with pytest.raises(ValueError, match="incomplete"):
        d.analyze(records[:1])
    with pytest.raises(ValueError, match="draws"):
        d.analyze(records[::-1])
    records[0]["choice"][0, 0] = 0
    with pytest.raises(ValueError, match="winner"):
        d.analyze(records)


def test_registered_digest_guards(tmp_path, monkeypatch):
    (tmp_path/"report.json").write_text("{}")
    with pytest.raises(ValueError, match="changed registered"):
        d.verified(tmp_path)
    (tmp_path/"diversity_diagnostic.json").write_text("{}")
    monkeypatch.setattr(d, "EARLIER", tmp_path)
    with pytest.raises(ValueError, match="changed earlier"):
        d.earlier()


def test_reproduction_and_bad_decision_hash(monkeypatch):
    result = d.report()
    assert result == r.read(r.EVIDENCE/"diversity_diagnostic.json")
    assert result["exploratory"] and "primary_pass" not in result
    assert result["earlier_cohort"]["all_eight_identical"]["panels"] == 178
    assert result["all_eight_identical"]["panels"] == 191
    assert result["all_eight_failed"]["net_longer_returns"] == 167
    original = r.sha
    monkeypatch.setattr(r, "sha", lambda p: "0"*64 if p.name == "decisions.npz" else original(p))
    with pytest.raises(ValueError, match="sealed decision"):
        d.verified(r.EVIDENCE)
