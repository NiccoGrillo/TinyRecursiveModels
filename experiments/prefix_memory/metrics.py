"""Offline evaluation helpers. A grid's position in a pool is not a class label."""
import numpy as np


def score(pred, questions, answers, scorer):
    """Predictions [depth, layout, path, position]. CPU only, after selection."""
    if pred.ndim != 4 or questions.shape != answers.shape or questions.shape != pred.shape[1::2]:
        raise ValueError("unmatched layouts")
    shape = pred.shape[:-1]
    exact, shortest, strict = (np.empty(shape, bool) for _ in range(3))
    first = np.empty(shape, np.int16)
    for i, (x, y) in enumerate(zip(questions, answers, strict=True)):
        cache = {}
        for d in range(len(pred)):
            earlier = {}
            for k, grid in enumerate(pred[d,i]):
                key = grid.tobytes()
                first[d,i,k] = earlier.setdefault(key,k)
                if key not in cache:
                    ok = bool(scorer.score_maze(x, grid, y)["shortest_path"])
                    legal = ((grid == x) | ((x == scorer.EMPTY) & (grid == scorer.PATH))).all()
                    cache[key] = np.array_equal(grid, y), ok, ok and legal
                exact[d,i,k], shortest[d,i,k], strict[d,i,k] = cache[key]
    if np.any(exact & ~strict):
        raise ValueError("reference lost under strict scoring")
    return dict(exact=exact, shortest=shortest, strict=strict, first=first)


def policies(energy, flags, first):
    """Return layout-wise arrays for every dyadic prefix, including net losses."""
    n,k = energy.shape
    if (k < 1 or k & (k-1) or flags.shape != (n,k) or first.shape != (n,k) or
            not np.isfinite(energy).all() or flags.dtype != np.bool_):
        raise ValueError("bad pool")
    rows = np.arange(n)
    out = {}
    for j in range(k.bit_length()):
        w = 2**j
        winner = energy[:,:w].argmin(1)
        available = flags[:,:w].any(1)
        selected = flags[rows, winner]
        unique = np.sum(first[:,:w] == np.arange(w), axis=1)
        item = dict(selected=selected, available=available, unique=unique, winner=winner,
                    overlooked=available & ~selected)
        if w > 1:
            prev = out[w//2]
            item.update(added=available & ~prev["available"],
                        rescued=selected & ~prev["selected"],
                        displaced=~selected & prev["selected"])
        out[w] = item
    return out


def paired(a,b,seed=27611):
    """Rows are fits, columns are independent puzzles. Bootstrap entire puzzle blocks."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 2 or not a.size:
        raise ValueError("expected matched fit × layout arrays")
    delta = a.astype(float)-b.astype(float)
    means = delta.mean(0)
    # Multinomial sampling of the empirical distribution is equivalent to
    # resampling puzzle indices. Keep each paired seed vector together first.
    val, counts = np.unique(means, return_counts=True)
    lo, hi = (None, None)
    if len(val)>1:
        rng = np.random.default_rng(seed)
        multiplicities = rng.multinomial(len(means), counts/len(means), size=20000)
        boot = (multiplicities * val).sum(axis=1) / len(means)
        lo,hi = np.quantile(boot,[.025,.975])*100
    return dict(puzzles=len(means), fits=len(a), change_pp=100*means.mean(),
                by_fit_pp=(delta.mean(1)*100).tolist(), low_pp=lo, high_pp=hi,
                gains=(delta>0).sum(1).tolist(), losses=(delta<0).sum(1).tolist())
