"""Measured host snapshots. The executor receives inputs and an empty log only."""
from time import perf_counter
import numpy as np
import torch

from experiments.adaptive_depth.roll import N

DEADLINES = (800,1200,1600,2000)


def eligible(times,deadline):
    return int(np.searchsorted(times,deadline,side="right"))-1


class Log:
    def __init__(self):
        self.rows = []
        self.info = {}
        torch.cuda.synchronize()
        self.start = perf_counter()

    def publish(self,grid,work,calls):
        # Freeze the complete result on host. No solution is available on this path.
        host = grid.detach().to(device="cpu",copy=True).numpy()
        torch.cuda.synchronize()
        ms = 1000*(perf_counter()-self.start)
        self.rows.append((ms,host,work.copy(),int(calls)))
        return ms

    def score(self,y):
        times = [v[0] for v in self.rows]
        assert times and np.isfinite(times).all() and (np.diff(times)>=0).all()
        work = np.stack([v[2] for v in self.rows])
        calls = np.array([v[3] for v in self.rows])
        assert (np.diff(work,axis=0)>=0).all() and (np.diff(calls)>0).all()
        assert work.shape==(len(times),N) and (work>=0).all()
        # Save only grids' correct-cell counts, never labels or grid values.
        indices = sorted({eligible(times,d) for d in DEADLINES}|{len(times)-1})
        checkpoints = {str(i):dict(correct=(self.rows[i][1]==y).sum(1).tolist(),
                       work=work[i].tolist()) for i in indices if i>=0}
        return dict(ms=times,calls=calls.tolist(),totals=work.sum(1).tolist(),
                    peak=work.max(1).tolist(),checkpoints=checkpoints,info=self.info)
