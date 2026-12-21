"""Check shared state, clocks and intervention content on synthetic tensors."""
import torch

from . import content, sudoku
from ..decision_stability.model import load_model,smoke_config
from ..grid_reader.panel import branch


def test_digit_rank_perturbation():
    x=torch.ones((3,81),dtype=torch.uint8)
    x[:,1]=8
    p=torch.rand((3,81,11))
    p[:,1:3]=0
    p[:,2,2:5]=torch.tensor([.44,.44,.12])
    best,second=list(branch(x,p))
    top,third=list(content.content_choices(x,p,"third"))
    assert torch.equal(top,best)
    assert (third[:,2]==4).all() and (third[:,1]==8).all() and (second[:,2]!=4).all()
    assert torch.equal(list(content.content_choices(x,p,"ordinary"))[1],x)


@torch.no_grad()
def test_shared_clocks():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    model = load_model(dict(smoke_config(), H_cycles=3, L_cycles=6, L_layers=2,
                            halt_max_steps=16))
    x=torch.randint(1,11,(4,81),dtype=torch.uint8)
    x[:,1:20]=1
    for i in ("0","1","2"):
        _,normal=sudoku.solve(model,x,"views"+i,5)
        _,full=sudoku.solve(model,x,"hybrid"+i,5)
        for group in ("third","ordinary"):
            _,new=content.solve(model,x,group+i,5)
            assert torch.equal(new[:,[0,1,3,4]],full[:,[0,1,3,4]])
            if group=="ordinary":
                assert torch.equal(new[:,[2,5]],normal[:,[10,23]])
