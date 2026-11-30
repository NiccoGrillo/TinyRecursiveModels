import torch

from .audit import singles
from .study import Engine, group_order, loss


def sample():
    # Make a valid Latin-pattern solution and hide a subset. Labels never enter Engine.forward.
    y=torch.tensor([[(r*3+r//3+c)%9 for r in range(9) for c in range(9)]])
    x=y+1
    x[:,::3]=0
    return x,y


def test_incidence_groups_partition_known_factor():
    order=group_order().reshape(4,81,9)
    for role in order:
        assert torch.equal(role.flatten().sort().values,torch.arange(729))
    assert order[0,0].tolist()==list(range(9))
    assert order[1,0].tolist()==list(range(0,81,9))
    assert order[2,0].tolist()==list(range(0,729,81))
    assert order[3,0].tolist()==[0,9,18,81,90,99,162,171,180]


def test_no_clamp_equals_eleven_serial_updates():
    torch.manual_seed(67)
    model=Engine()
    x,_=sample()
    with torch.no_grad():
        out=model(x,"case","no_clamp")
        unary=model.initial(x)
        zero=unary.new_zeros((len(x),4,729))
        ref=model.logits(unary,model.roll(unary,zero,11))
        torch.testing.assert_close(out["final"],ref,rtol=1e-5,atol=2e-5)
        torch.testing.assert_close(out["branch"][:,0],out["branch"][:,1])
        assert int(x[0,out["cell"][0]])==0


def test_correctness_labels_only_enter_loss():
    model=Engine()
    x,y=sample()
    out=model(x,"case")
    for invalid in (y,(y+1)%9):
        obj=loss(model,x,invalid,"case")
        assert torch.isfinite(obj)
        assert torch.equal(out["branch"],model(x,"case")["branch"])
        assert torch.equal(out["digits"],model(x,"case")["digits"])


def test_singleton_scoring_control():
    x,y=sample()
    mostly_full=(y+1).flatten().tolist()
    mostly_full[1]=0
    solved,rounds=singles(mostly_full)
    assert solved==(y+1).flatten().tolist() and rounds==1
    untouched,_=singles([0]*81)
    assert untouched==[0]*81
