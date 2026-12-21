"""Synthetic-only checks of C3 sampling guardrails. No generator or model runs."""
import hashlib
import io
import json

import pytest

from . import fresh as f


class Table:
    """Provide an in-memory CSV or binary artifact to the production audit."""
    name = "synthetic.csv"

    def __init__(self, raw):
        self.raw = raw

    def read_bytes(self):
        return self.raw

    def read_text(self):
        return self.raw.decode("ascii")

    def open(self, mode):
        assert mode == "rb"
        return io.BytesIO(self.raw)


class Bundle(dict):
    def __truediv__(self, filename):
        return self[filename]


def example(tied):
    # Four long horizontal corridors. Opening cell 1 adds an alternative
    # first turn without changing the canonical down-first reference.
    q = ["#"] * 900
    for r in (1, 3, 5, 7):
        q[r*30:r*30+30] = [" "] * 30
    q[89] = q[120] = q[209] = " "
    q[0], q[210] = "S", "G"
    y = "".join(q).replace(" ", "o")
    if tied:
        q[1] = " "
        y = y[:1] + " " + y[2:]
    return "".join(q), y


def table(*records):
    return Table(f.audit.HEADER + "".join(f",{x},{y},124\n" for x, y in records).encode())


def test_unfiltered_routes_and_input_only_export(monkeypatch):
    monkeypatch.setattr(f, "COUNT", 2)
    a, b = example(True), example(False)
    src = table(a, b)
    report = f.inspect_table(src, set())
    assert report["unique_shortest"] == report["multiple_shortest"] == 1
    assert f.question_bytes(src) == (a[0] + b[0]).encode()
    assert b"o" not in f.question_bytes(src)
    with pytest.raises(ValueError, match="row count"):
        f.inspect_table(table(a), set())
    with pytest.raises(ValueError, match="incomplete question"):
        f.question_bytes(table(a))
    with pytest.raises(ValueError, match="question encoding"):
        f.question_bytes(table((a[1], a[1]), b))
    with pytest.raises(ValueError, match="canonical shortest"):
        f.inspect_table(table((a[0], a[0]), b), set())


def test_wall_exclusion_ignores_endpoints_and_orientation(monkeypatch):
    monkeypatch.setattr(f, "COUNT", 2)
    a, b = example(True), example(False)
    x = a[0].replace("S", " ").replace("G", " ")
    transposed = "".join(x[i::30] for i in range(30))
    with pytest.raises(ValueError, match="earlier split"):
        f.inspect_table(table(a, b), {f.maze.key(transposed[::-1])})
    with pytest.raises(ValueError, match="duplicate D4"):
        f.inspect_table(table(a, a), set())


def test_receipt_rejects_changed_questions_and_draws(monkeypatch):
    monkeypatch.setattr(f, "COUNT", 2)
    monkeypatch.setattr(f, "BATCH", 1)
    counts = dict.fromkeys((*f.maze.EXCLUSIONS, f.CHALLENGE), 1)
    monkeypatch.setattr(f, "exclusions", lambda _: (set(), counts))
    source = table(example(True), example(False))
    data = f.question_bytes(source)
    manifest = f.receipt(source, data, set(), counts)
    assert manifest["questions_sha256"] == hashlib.sha256(data).hexdigest()
    assert manifest["previous"][f.CHALLENGE][1] == f.CHALLENGE_SHA
    assert set(manifest["previous"]) == set(f.maze.EXCLUSIONS) | {f.CHALLENGE}
    files = Bundle({"test.csv": source, "questions.bin": Table(data),
                    "fresh.json": Table(json.dumps(manifest).encode())})
    assert f.prepare(files, verify=True) == manifest
    files["questions.bin"] = Table(data[::-1])
    with pytest.raises(ValueError, match="receipt changed"):
        f.prepare(files, verify=True)
    files["questions.bin"] = Table(data)
    manifest["draws"]["stride"] += 1
    files["fresh.json"] = Table(json.dumps(manifest).encode())
    with pytest.raises(ValueError, match="receipt changed"):
        f.prepare(files, verify=True)


def test_frozen_sources_and_prior_coverage(monkeypatch):
    assert all(f.maze.digest(p) == sha for p, sha in f.PINNED.items())
    assert len(f.maze.EXCLUSIONS) == 24
    monkeypatch.setattr(f, "PREVIOUS_MASKS", 0)
    monkeypatch.setattr(f.maze, "exclude", lambda _: (set(), {}))
    with pytest.raises(ValueError, match="historical wall"):
        f.exclusions(Bundle())
    monkeypatch.setattr(f.maze, "exclude", lambda _: (set(), dict.fromkeys(f.maze.EXCLUSIONS, 1)))
    with pytest.raises(ValueError, match="challenge.csv digest"):
        f.exclusions(Bundle({f.CHALLENGE: table(example(True))}))


def test_draws_are_global_and_disjoint():
    assert (f.SEED, f.COUNT, f.BATCH, f.FITS) == (62092117, 32768, 16, (17, 53))
    seeds = set()
    for fit in f.FITS:
        for batch in range(2048):
            d, r = f.draws(fit, batch)
            assert d == 231000000 + 1000000 * fit + 100 * batch
            assert r == d + 20
            seeds.update([d, r, r+7, r+8])
    assert len(seeds) == 4 * 2048 * 2
    for args in ((17, -1), (17, 2048), (17, 0.5), (42, 0)):
        with pytest.raises(ValueError, match="global batch"):
            f.draws(*args)
