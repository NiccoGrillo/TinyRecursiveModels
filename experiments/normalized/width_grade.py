"""Grade sealed Maze-Hard proposals on CPU, separately from prediction.

The caller supplies the pinned EBR evaluator and verifies seals and layout
order. Selector indices refer to the narrowed panel, never the whole archive.
"""
import numpy as np


METRICS = ("exact", "strict", "shortest")
SELECTORS = ("local", "vote", "energy", "available")


def _array(x):
    return isinstance(x, np.ndarray) and not np.ma.isMaskedArray(x)


def _check_flags(flags):
    if (not _array(flags) or flags.ndim != 3 or flags.shape[-1] != len(METRICS)
            or not flags.size or flags.dtype != np.bool_):
        raise ValueError("expected nonempty boolean flags [layout,candidate,3]")
    if (flags[..., :-1] & ~flags[..., 1:]).any():
        raise ValueError("exact must imply strict and strict must imply shortest")


def grade(questions, answers, grids, maze):
    """Return bool [layout,candidate,metric] for aligned integer token arrays."""
    if (not all(_array(v) for v in (questions, answers, grids))
            or questions.ndim != 2 or answers.shape != questions.shape
            or questions.dtype.kind not in "iu" or answers.dtype.kind not in "iu"
            or grids.ndim != 3 or grids.shape[::2] != questions.shape
            or grids.dtype != np.uint8 or not grids.size or grids.max() > 5):
        raise ValueError("expected aligned integer [N,L] references and uint8 [N,K,L] grids")
    flags = np.empty((*grids.shape[:2], len(METRICS)), dtype=bool)
    for i, (x, y, bank) in enumerate(zip(questions, answers, grids, strict=True)):
        cache = {}
        for j, grid in enumerate(bank):
            key = grid.tobytes()
            if key not in cache:
                shortest = bool(maze.score_maze(x, grid, y)["shortest_path"])
                # Only a blank (2) may change, and only to a path mark (5).
                preserved = ((grid == x) | ((x == 2) & (grid == 5))).all()
                cache[key] = (np.array_equal(grid, y), shortest and preserved, shortest)
            flags[i, j] = cache[key]
    _check_flags(flags)
    return flags


def outcomes(flags, picks):
    """Return [N,4,3] for local, vote, energy, then metric-wise availability."""
    _check_flags(flags)
    n, k, _ = flags.shape
    if (not _array(picks) or picks.shape != (n, len(SELECTORS)-1)
            or picks.dtype.kind not in "iu" or picks.min() < 0 or picks.max() >= k):
        raise ValueError("expected three valid panel-local indices per layout")
    selected = np.take_along_axis(flags, picks[..., None], axis=1)
    return np.concatenate((selected, flags.any(axis=1, keepdims=True)), axis=1)
