"""Checks for a dated, honest original-training snapshot."""
import copy
from pathlib import Path
import tempfile

import pytest

from .build import collect, ROOT
from .normalized import validate_normalized
from experiments.normalized.snapshot import progress


def test_snapshot_independent_and_consistent():
    d = collect()
    n = d["normalized"]
    assert {j["id"] for j in n["jobs"]}.isdisjoint(j["id"] for j in d["jobs"])
    assert "experiments/normalized/LOCK.md" in d["hashes"]
    assert [p["id"] for p in d["plans"][:3]] == ["normalized", "crossmaze", "coherent"]
    for change in (dict(final="a"*64,steps=0,points=[]),dict(minutes=601),dict(steps=-1),
                   dict(points=[[1,1.,float("nan"),1]],steps=1)):
        bad = copy.deepcopy(n)
        bad["jobs"][0].update(change)
        with pytest.raises(AssertionError):
            validate_normalized(bad, ROOT)


def test_progress_omits_raw_text_and_partial_lines():
    with tempfile.TemporaryDirectory() as td:
        log = Path(td)/"test.log"
        assert progress(log, 17) == []
        log.write_text('note\nprogress {"seed":17,"total_steps":50000,"step":1,"fit_seconds":20.5,'
                       '"loss":2.5,"peak_bytes":200,"other":"secret"}\nprogress {"step":')
        assert progress(log, 17) == [[1,20.5,2.5,200]]
        with pytest.raises(AssertionError):
            progress(log, 53)
