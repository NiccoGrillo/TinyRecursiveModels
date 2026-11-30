"""Score the pre-registered capped classical executor locally, after fixing all guides."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from experiments.parallel_hypotheses_casesearch import study as engine
from .search import CAPS, compare, solve


def valid(candidate, board):
    if min(candidate) < 1 or max(candidate) > 9:
        return False
    return all(not clue or x == clue for x, clue in zip(candidate, board)) and engine.solved(engine.candidates(candidate))


def evaluate(task):
    row, a, b, serial, raw = task
    board, y = row["board"], row["solution"]
    blank = np.flatnonzero(np.array(board) == 0)
    shifted = b.copy()
    shifted[blank] = b[np.roll(blank, 1)]
    raw['vote'] = (a+b).argmax(1) + 1
    cert = {k: valid(pred, board) for k, pred in raw.items()}
    assert all(v == np.array_equal(raw[k], y) for k,v in cert.items())
    trace = engine.Trace(1000)
    root = engine.candidates(board)
    assert engine.close(root, trace)
    caps = {}
    attribution = {}
    for cap in CAPS:
        arms = compare(board, a, b, serial, cap)
        arms['displaced'] = solve(board, a+shifted, cap)
        if cap == 16:
            for k, guide in [('prob_average', np.logaddexp(a,b)), ('max', np.maximum(a,b))]:
                arms[k] = solve(board, guide, cap)
        exact = {}
        for k, (answer, _) in arms.items():
            assert answer is None or answer == y
            exact[k] = answer is not None
        caps[cap] = dict(exact=exact, sweeps={k:t for k, (_, t) in arms.items()})
        strict = exact['fused'] and not any([cert['a'],cert['b'],exact['a'],exact['b']])
        if cap == 16 and strict:
            pred_a, pred_b = a.argmax(1)+1, b.argmax(1)+1
            for k, own, other in [('a',pred_a,pred_b), ('b',pred_b,pred_a)]:
                sites = blank[(own[blank] == np.array(y)[blank]) & (other[blank] != np.array(y)[blank])]
                unused = np.setdiff1d(blank,sites)
                seed = int(hashlib.sha256((row['id']+'/'+k).encode()).hexdigest()[:16],16)
                sham = np.random.default_rng(seed).choice(unused,len(sites),replace=False) if len(unused)>=len(sites) else None
                def remove(indices):
                    guide = a+b
                    guide[indices] = 2*(b if k=='a' else a)[indices]
                    return solve(board,guide,cap)[0] is not None
                attribution[k] = dict(count=len(sites),removed_exact=remove(sites),sham_exact=None if sham is None else remove(sham))
    missing = (raw['a'] != y) & (raw['b'] != y)
    true_a = (raw['a'] == y) & (raw['b'] != y)
    true_b = (raw['b'] == y) & (raw['a'] != y)
    return dict(id=row["id"], shared_blank_errors=int(missing[blank].sum()),
                exclusive_correct=[int(m[blank].sum()) for m in (true_a,true_b)], root_solved=engine.solved(root), raw=cert, caps=caps, attribution=attribution)


def main():
    p=argparse.ArgumentParser()
    for k in ("data","scores","metadata","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    meta=json.loads(args.metadata.read_text())
    for f,key in [(args.data,'data_sha'),(args.scores,'scores_sha')]:
        assert hashlib.sha256(f.read_bytes()).hexdigest()==meta[key]
    rows=json.loads(args.data.read_text())
    z=np.load(args.scores,allow_pickle=False)
    assert z['ids'].tolist()==[r['id'] for r in rows]
    arrays={k:z[k] for k in z.files if k!='ids'}
    tasks=[(r,*(arrays[k][i] for k in ('a','b','serial')),
            {k:arrays['raw_'+k][i] for k in ('a','b','serial')}) for i,r in enumerate(rows)]
    t=perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        outcomes=list(pool.map(evaluate,tasks,chunksize=8))
    args.out.write_text(json.dumps(dict(rows=outcomes,wall_seconds=perf_counter()-t,workers=args.workers,
        metadata=meta),separators=(',',':'))+'\n')


if __name__=='__main__':main()
