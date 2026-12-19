"""Repartition one wave after every puzzle has paid six steps."""
import numpy as np


def order(stopped, confidence):
    """Return original row indices in the order of sixteen new pools of 64.

    Rank active rows by increasing confidence, preserving ties. Append stopped
    rows in input order. Deal successive groups of 16 left to right, then
    right to left. Use this same permutation for all later budget decisions.
    For a pool-ordered result, scatter with original[permutation] = result.
    """
    if hasattr(stopped, "detach"):
        stopped = stopped.detach().cpu().numpy()
    if hasattr(confidence, "detach"):
        confidence = confidence.detach().cpu().double().numpy()
    stopped = np.asarray(stopped)
    confidence = np.asarray(confidence)
    if stopped.shape != (1024,) or confidence.shape != (1024,):
        raise ValueError("Both inputs must contain one 1,024-row wave")
    if stopped.dtype != np.bool_ or not np.isfinite(confidence).all():
        raise ValueError("Expected boolean stops and finite confidence scores")

    active = np.flatnonzero(~stopped)
    ranked = active[np.argsort(confidence[active], kind="stable")]
    rounds = np.concatenate((ranked, np.flatnonzero(stopped))).reshape(64, 16)
    rounds[1::2] = rounds[1::2, ::-1].copy()
    return rounds.T.ravel()


def test_order():
    rows = np.arange(1024)
    scores = (rows % 13) / 13
    for stopped in (rows < 0, rows % 3 == 0, rows >= 33, rows >= 0):
        perm = order(stopped, scores)
        assert np.array_equal(np.sort(perm), rows)
        sizes = (~stopped[perm]).reshape(16, 64).sum(1)
        assert sizes.max() - sizes.min() <= 1
        expected = sorted(rows, key=lambda i: (stopped[i], 0 if stopped[i] else scores[i]))
        for rank, row in enumerate(expected):
            slot, pool = divmod(rank, 16)
            if slot % 2:
                pool = 15 - pool
            assert perm[64 * pool + slot] == row
        assert np.array_equal(scores[perm][np.argsort(perm)], scores)


if __name__ == "__main__":
    test_order()
