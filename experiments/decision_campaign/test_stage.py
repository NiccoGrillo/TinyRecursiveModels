from .stage import PACKAGES, build


def test_staged_packages():
    tags = {p.stem for p in PACKAGES.glob("*.sha256")}
    assert {"pairfit1", "live1", "value1", "grid1", "eval1", "sequence", "paircache1"} <= tags
    for tag in tags:
        assert build(tag, None) >= 2
