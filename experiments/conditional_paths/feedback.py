"""Training-only terminal labels. Strict flag from the original EBR evaluation."""
from pathlib import Path
import numpy as np
import torch

from backbone import checked
from evaluators import maze_path

SCORER = "4692a13c8df179f04ed85babfae00a78a20856d10713d7217f0ecd351c0bf585"


def verify():
    checked(Path(maze_path.__file__),SCORER)


@torch.no_grad()
def strict(tokens,labels,predictions):
    """[variant, pair, batch, position]. No route is provided to the network."""
    x,y = tokens.byte().cpu().numpy(), labels.byte().cpu().numpy()
    pred = predictions.byte().cpu().numpy()
    ok = (pred==y).all(-1)  # all reference labels independently certified
    seen = {}
    for branch,pair,i in zip(*np.nonzero(~ok)):
        grid = pred[branch,pair,i]
        key = (i,grid.tobytes())
        if key not in seen:
            same = (grid==x[i]) | ((x[i]==maze_path.EMPTY) & (grid==maze_path.PATH))
            seen[key] = same.all() and bool(maze_path.score_maze(x[i],grid,y[i])["shortest_path"])
        ok[branch,pair,i] = seen[key]
    return torch.as_tensor(ok, device=tokens.device)


def grade(tokens,labels,out):
    return strict(tokens,labels,torch.stack([w.grid() for w in (out.native,out.shadow,out.acted)]))
