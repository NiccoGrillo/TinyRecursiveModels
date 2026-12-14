"""Tests of scoring on artificial arrays, no model."""
import torch
from .audit import diagnostics


def test_audit_other_cells_and_truth_ranks():
    x = torch.ones(3,81,dtype=torch.long)
    x[:,1] = 2
    y = torch.full_like(x,3)
    y[:,1] = 2
    grids = y[:,None].repeat(1,24,1)
    grids[0,6,0] = 4
    grids[1,6,10] = 4
    grids[2,6,80] = 4
    digits = torch.arange(2,11).expand(3,-1)
    m = diagnostics((x,torch.zeros(3,dtype=torch.long),digits,torch.zeros(3,dtype=torch.bool),
                     grids,torch.zeros(3,24)),y)
    assert m["true_rank"]==[1,1,1] and m["blanks"]==[79]*3
    assert [r[6] for r in m["spoiled"]]==[0,1,1]
    assert [r[6] for r in m["distant"]]==[60,60,59]
    assert not m["legal"][0][0] and m["legal"][0][1] and not m["pivot"][0][6]
